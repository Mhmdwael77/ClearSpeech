"""Large-scale, resumable ClearSpeechNet training (v3 / v4) on a 4 GB GPU.

Differences from src/training.py (v1 / v2, small in-memory data):
  * Disk streaming: random crops are read straight from FLAC/WAV files (soundfile seeks), so 50 h of
    speech + noise never has to fit in RAM; a background thread prepares batches while the GPU trains.
  * Resumable: ``last.pt`` holds model, optimizer, LR schedule, AMP scaler, sampler RNG, epoch and the
    history; ``train_v2`` continues from it automatically. ``best.pt`` = best validation criterion.
  * Gradient accumulation (``accum_steps``) keeps the effective batch while fitting in 4 GB.
  * Every epoch logs validation SI-SDR AND the frozen-Whisper-encoder feature distance (src/asr_loss.py),
    for the spectral recipe (v3) as well as the ASR-aware fine-tune (v4).
Validation data is held out from the TRAINING pool (speakers / videos / noise recordings), never dev/test.
"""
from __future__ import annotations

import csv
import json
import math
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .dataset import read_manifest
from .enhancement.clearspeech_net import ClearSpeechNet, compressed_spectral_loss, load_checkpoint, si_sdr
from .noise import read_noise_manifest

SR = 16_000


class DiskMixtureSampler:
    """On-the-fly mixtures from files: same recipe as src/training.MixtureSampler, read from disk."""

    def __init__(self, speech: dict[str, list[tuple[str, int]]], noise: list[tuple[str, int]], cfg: dict, seed: int):
        self.speech = {k: v for k, v in speech.items() if v}
        if not self.speech or not noise:
            raise ValueError("DiskMixtureSampler needs speech and noise files")
        self.noise = noise
        self.seg = int(cfg["segment_s"] * SR)
        self.snr_lo, self.snr_hi = cfg["snr_range_db"]
        self.clean_prob = cfg["clean_prob"]
        self.rng = np.random.default_rng(seed)

    def _crop(self, path: str, frames: int, n: int, loop: bool) -> np.ndarray:
        if frames >= n:
            start = int(self.rng.integers(0, frames - n + 1))
            x, _ = sf.read(path, start=start, frames=n, dtype="float32", always_2d=True)
            x = x.mean(axis=1)
        else:
            x, _ = sf.read(path, dtype="float32", always_2d=True)
            x = x.mean(axis=1)
            if loop:
                x = np.tile(x, int(np.ceil(n / max(len(x), 1))) + 1)
                o = int(self.rng.integers(0, len(x) - n + 1))
                return x[o:o + n]
            out = np.zeros(n, np.float32)
            o = int(self.rng.integers(0, n - len(x) + 1))
            out[o:o + len(x)] = x
            return out
        if len(x) < n:
            x = np.pad(x, (0, n - len(x)))
        return x

    def sample(self) -> tuple[np.ndarray, np.ndarray, float]:
        langs = sorted(self.speech)
        for _ in range(20):
            items = self.speech[langs[int(self.rng.integers(0, len(langs)))]]
            j = int(self.rng.integers(0, len(items)))
            path, frames = items[j]
            try:
                clean = self._crop(path, frames, self.seg, loop=False)
            except Exception as exc:  # unreadable speech file: drop it (logged once) and draw again
                print(f"[sampler] dropping unreadable speech file {path}: {exc}", flush=True)
                items.pop(j)
                continue
            ps = float(np.mean(clean ** 2))
            if ps > 1e-7:
                break
        while True:  # an unreadable noise file is dropped (logged once) instead of killing a long run
            i = int(self.rng.integers(0, len(self.noise)))
            npath, nframes = self.noise[i]
            try:
                noise = self._crop(npath, nframes, self.seg, loop=True)
                break
            except Exception as exc:
                print(f"[sampler] dropping unreadable noise file {npath}: {exc}", flush=True)
                self.noise.pop(i)
        if self.rng.random() < self.clean_prob or np.mean(noise ** 2) < 1e-10:
            snr, noisy = float("inf"), clean.copy()
        else:
            snr = float(self.rng.uniform(self.snr_lo, self.snr_hi))
            g = math.sqrt(ps / (float(np.mean(noise ** 2)) * 10 ** (snr / 10)))
            noisy = clean + g * noise
        k = 10 ** (self.rng.uniform(-35, -15) / 20) / (math.sqrt(float(np.mean(noisy ** 2))) + 1e-9)
        peak = float(np.max(np.abs(noisy))) * k
        if peak > 0.99:
            k *= 0.99 / peak
        return (noisy * k).astype(np.float32), (clean * k).astype(np.float32), snr

    def batch(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        pairs = [self.sample()[:2] for _ in range(n)]
        return torch.from_numpy(np.stack([p[0] for p in pairs])), torch.from_numpy(np.stack([p[1] for p in pairs]))


class Prefetcher:
    """Background thread that keeps ``depth`` batches ready (file I/O overlaps GPU work)."""

    def __init__(self, sampler: DiskMixtureSampler, batch_size: int, depth: int = 6):
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.sampler, self.bs, self.stop = sampler, batch_size, threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop.is_set():
            try:
                self.q.put(self.sampler.batch(self.bs), timeout=1)
            except queue.Full:
                continue

    def next(self):
        return self.q.get()

    def close(self):
        self.stop.set()


def file_lists(cfg: dict, tc: dict) -> dict:
    """(path, frames) lists for speech per language and noise, from the v2 training manifests."""
    mdir = Path(tc.get("manifest_dir", cfg["paths"]["manifests"]))
    out = {}
    for part in ("train", "val"):
        utts = read_manifest(mdir / f"train_speech_{part}.csv")
        out[f"speech_{part}"] = {lang: [(str(u.audio_path), int(round((u.duration_s or 0) * SR)) or sf.info(str(u.audio_path)).frames)
                                        for u in utts if u.language == lang] for lang in ("en", "ar")}
    noise = read_noise_manifest(mdir / "noise_train.csv")
    out["noise_train"] = [(n.path, int(n.duration_s * SR)) for n in noise if n.part == "train"]
    out["noise_val"] = [(n.path, int(n.duration_s * SR)) for n in noise if n.part == "train_val"]
    return out


@torch.no_grad()
def evaluate(model, val_noisy, val_clean, device, asr_loss=None, batch=16) -> dict:
    model.eval()
    losses, d_in, d_out, asr = [], [], [], []
    for i in range(0, len(val_noisy), batch):
        x, s = val_noisy[i:i + batch].to(device), val_clean[i:i + batch].to(device)
        y, mask, spec = model(x)
        losses.append(float(compressed_spectral_loss(spec * mask, model.stft(s))) * len(x))
        d_in.append(si_sdr(x, s).cpu())
        d_out.append(si_sdr(y, s).cpu())
        if asr_loss is not None:
            for j in range(0, len(x), 8):
                with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                    asr.append(float(asr_loss(y[j:j + 8], s[j:j + 8])) * len(y[j:j + 8]))
    d_in, d_out = torch.cat(d_in), torch.cat(d_out)
    ok = torch.isfinite(d_in) & torch.isfinite(d_out) & (d_in < 60)
    model.train()
    res = {"val_loss": sum(losses) / len(val_noisy), "val_si_sdr_in_db": float(d_in[ok].mean()),
           "val_si_sdr_out_db": float(d_out[ok].mean()), "val_si_sdr_improvement_db": float((d_out - d_in)[ok].mean())}
    if asr_loss is not None:
        res["val_whisper_distance"] = sum(asr) / len(val_noisy)
    return res


def train_v2(cfg: dict, section: str, log=print) -> Path:
    """Train per ``cfg[section]`` (merged over ``cfg['training']``); resumes from ``out_dir/last.pt``."""
    tc = {**cfg["training"], **cfg[section]}
    asr_aware = bool(tc.get("asr_aware", False))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(tc["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["seed"])
    torch.manual_seed(seed)

    files = file_lists(cfg, tc)
    count = lambda d: {k: len(v) for k, v in d.items()}  # noqa: E731
    log(f"speech files: train {count(files['speech_train'])}, val {count(files['speech_val'])}; "
        f"noise files: {len(files['noise_train'])} train / {len(files['noise_val'])} val")
    val_noisy, val_clean = DiskMixtureSampler(files["speech_val"], files["noise_val"], tc, seed + 1).batch(tc["val_samples"])

    from .asr_loss import WhisperFeatureLoss
    whisper_loss = WhisperFeatureLoss(tc.get("whisper_model", "small"), tc.get("feature_layers", [4, 8, 12]), device) \
        if (asr_aware or tc.get("log_whisper_distance", True)) else None
    w_asr = float(tc.get("asr_weight", 0.0)) if asr_aware else 0.0

    if tc.get("init_checkpoint"):
        model, init = load_checkpoint(tc["init_checkpoint"], device)
        log(f"initialised from {tc['init_checkpoint']} (epoch {init.get('epoch')})")
    else:
        model = ClearSpeechNet(**tc["model"]).to(device)
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    accum = int(tc.get("accum_steps", 1))
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    total_updates = tc["max_epochs"] * tc["steps_per_epoch"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc["lr"], total_steps=total_updates, pct_start=0.05)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    sampler = DiskMixtureSampler(files["speech_train"], files["noise_train"], tc, seed)
    history, best, start_epoch, elapsed0 = [], float("inf"), 1, 0.0

    last = out_dir / "last.pt"
    if last.is_file():  # ---- resume
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer"])
        # keep the schedule's progress but apply the CURRENT length, so a run can be extended
        # (more epochs / a longer budget) without OneCycleLR overrunning its old total
        total, phases = sched.total_steps, sched._schedule_phases
        sched.load_state_dict(ck["scheduler"])
        sched.total_steps, sched._schedule_phases = total, phases
        scaler.load_state_dict(ck["scaler"])
        sampler.rng.bit_generator.state = ck["sampler_rng"]
        history, best, start_epoch = ck["history"], ck["best"], ck["epoch"] + 1
        elapsed0 = history[-1]["elapsed_min"] if history else 0.0
        log(f"resumed from {last} at epoch {ck['epoch']} (best {best:.4f})")
    log(f"ClearSpeechNet {model.num_parameters():,} params on {device}; batch {tc['batch_size']} x accum {accum}; "
        f"{'ASR-aware (weight ' + str(w_asr) + ')' if asr_aware else 'spectral loss'}; lr {tc['lr']}")

    pre = Prefetcher(sampler, tc["batch_size"])
    t_start = time.time()
    hist_path = out_dir / "history.csv"
    try:
        for epoch in range(start_epoch, tc["max_epochs"] + 1):
            t0, run_loss = time.time(), 0.0
            for _ in range(tc["steps_per_epoch"]):
                opt.zero_grad(set_to_none=True)
                for _a in range(accum):
                    x, s = pre.next()
                    x, s = x.to(device, non_blocking=True), s.to(device, non_blocking=True)
                    spec, clean_spec = model.stft(x), model.stft(s)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        mask = model.estimate_mask(spec)
                    loss = compressed_spectral_loss(spec * mask.float(), clean_spec)
                    if asr_aware:
                        y = model.istft(spec * mask.float(), x.shape[-1])
                        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                            loss = loss + w_asr * whisper_loss(y, s)
                    scaler.scale(loss / accum).backward()
                    run_loss += float(loss.detach()) / accum
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
                scaler.step(opt)
                scaler.update()
                sched.step()
            m = evaluate(model, val_noisy, val_clean, device, asr_loss=whisper_loss)
            crit = m["val_loss"] + (w_asr * m.get("val_whisper_distance", 0.0) if asr_aware else 0.0)
            row = {"epoch": epoch, "train_loss": run_loss / tc["steps_per_epoch"], **m, "val_criterion": crit,
                   "lr": sched.get_last_lr()[0], "epoch_s": time.time() - t0,
                   "elapsed_min": elapsed0 + (time.time() - t_start) / 60}
            history.append(row)
            with open(hist_path, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(row))
                w.writeheader()
                w.writerows(history)
            base = {"model_config": model.config, "state_dict": model.state_dict(), "epoch": epoch, **m,
                    "training_config": tc, "section": section, "seed": seed,
                    "trained_at": datetime.now().isoformat(timespec="seconds")}
            flag = ""
            if crit < best:
                best = crit
                torch.save(base, out_dir / "best.pt")
                flag = "  * best"
            torch.save({**base, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                        "scaler": scaler.state_dict(), "sampler_rng": sampler.rng.bit_generator.state,
                        "history": history, "best": best}, last.with_suffix(".tmp"))
            last.with_suffix(".tmp").replace(last)  # atomic: a crash never leaves a half-written last.pt
            wd = f"  whisper {m['val_whisper_distance']:.4f}" if "val_whisper_distance" in m else ""
            log(f"epoch {epoch:3d}  train {row['train_loss']:.4f}  val {m['val_loss']:.4f}{wd}  "
                f"SI-SDR {m['val_si_sdr_in_db']:.2f} -> {m['val_si_sdr_out_db']:.2f} dB "
                f"(+{m['val_si_sdr_improvement_db']:.2f})  {row['epoch_s']:.0f}s{flag}")
            if row["elapsed_min"] >= tc["max_minutes"]:
                log(f"time budget of {tc['max_minutes']} min reached after epoch {epoch}")
                break
    finally:
        pre.close()
    (out_dir / "training_summary.json").write_text(json.dumps({
        "section": section, "asr_aware": asr_aware, "best_criterion": best, "epochs_run": len(history),
        "best_epoch": min(history, key=lambda r: r["val_criterion"])["epoch"] if history else None,
        "parameters": model.num_parameters(), "device": device, "final": history[-1] if history else None},
        indent=2), encoding="utf-8")
    return out_dir / "best.pt"
