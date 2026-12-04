"""Training data pipeline and loop for ClearSpeechNet.

On-the-fly mixing (every step sees new mixtures):
  * pick a language with probability 1/2, then a training utterance
  * random ``segment_s`` crop of speech (zero-padded at a random position if shorter)
  * random training-noise file and offset (looped if too short)
  * SNR ~ Uniform(snr_range_db); with probability ``clean_prob`` no noise at all
  * random overall level (-35 .. -15 dBFS RMS), rescaled if the peak would clip
Validation uses a FIXED, seeded set built from held-out training speakers/sentences and
held-out training noise files - never from the dev/test sets.
"""
from __future__ import annotations

import csv
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .audio_io import load_audio
from .dataset import read_manifest
from .enhancement.clearspeech_net import ClearSpeechNet, compressed_spectral_loss, si_sdr
from .noise import read_noise_manifest

SR = 16_000


def _to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16)


class MixtureSampler:
    def __init__(self, speech_by_lang: dict[str, list[np.ndarray]], noises: list[np.ndarray], cfg: dict, seed: int):
        self.speech = {k: v for k, v in speech_by_lang.items() if v}
        if not self.speech or not noises:
            raise ValueError("MixtureSampler needs speech and noise")
        self.noises = noises
        self.seg = int(cfg["segment_s"] * SR)
        self.snr_lo, self.snr_hi = cfg["snr_range_db"]
        self.clean_prob = cfg["clean_prob"]
        self.rng = np.random.default_rng(seed)

    def _crop(self, x: np.ndarray, n: int) -> np.ndarray:
        x = x.astype(np.float32) / 32768.0
        if len(x) >= n:
            o = int(self.rng.integers(0, len(x) - n + 1))
            return x[o:o + n]
        out = np.zeros(n, np.float32)
        o = int(self.rng.integers(0, n - len(x) + 1))
        out[o:o + len(x)] = x
        return out

    def sample(self) -> tuple[np.ndarray, np.ndarray, float]:
        langs = sorted(self.speech)
        for _ in range(20):
            utts = self.speech[langs[int(self.rng.integers(0, len(langs)))]]
            clean = self._crop(utts[int(self.rng.integers(0, len(utts)))], self.seg)
            ps = float(np.mean(clean ** 2))
            if ps > 1e-7:
                break
        noise = self.noises[int(self.rng.integers(0, len(self.noises)))]
        if len(noise) < self.seg:
            noise = np.tile(noise, int(np.ceil(self.seg / len(noise))) + 1)
        noise = self._crop(noise, self.seg)
        if self.rng.random() < self.clean_prob or np.mean(noise ** 2) < 1e-10:
            snr, noisy = float("inf"), clean.copy()
        else:
            snr = float(self.rng.uniform(self.snr_lo, self.snr_hi))
            g = math.sqrt(ps / (float(np.mean(noise ** 2)) * 10 ** (snr / 10)))
            noisy = clean + g * noise
        target_rms = 10 ** (self.rng.uniform(-35, -15) / 20)
        k = target_rms / (math.sqrt(float(np.mean(noisy ** 2))) + 1e-9)
        peak = float(np.max(np.abs(noisy))) * k
        if peak > 0.99:
            k *= 0.99 / peak
        return (noisy * k).astype(np.float32), (clean * k).astype(np.float32), snr

    def batch(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        pairs = [self.sample()[:2] for _ in range(n)]
        return torch.from_numpy(np.stack([p[0] for p in pairs])), torch.from_numpy(np.stack([p[1] for p in pairs]))


def load_pools(cfg: dict) -> dict:
    mdir = Path(cfg["paths"]["manifests"])
    pools = {}
    for part in ("train", "val"):
        utts = read_manifest(mdir / f"train_speech_{part}.csv")
        pools[f"speech_{part}"] = {lang: [_to_int16(load_audio(u.audio_path, SR)) for u in utts if u.language == lang]
                                   for lang in ("en", "ar")}
    noise = read_noise_manifest(mdir / "noise_train.csv")
    pools["noise_train"] = [load_audio(n.path, SR) * 32767 for n in noise if n.part == "train"]
    pools["noise_val"] = [load_audio(n.path, SR) * 32767 for n in noise if n.part == "train_val"]
    pools["noise_train"] = [x.astype(np.int16) for x in pools["noise_train"]]
    pools["noise_val"] = [x.astype(np.int16) for x in pools["noise_val"]]
    return pools


@torch.no_grad()
def evaluate(model: ClearSpeechNet, val_noisy: torch.Tensor, val_clean: torch.Tensor, device: str,
             batch: int = 32, asr_loss=None) -> dict:
    model.eval()
    losses, sdr_in, sdr_out, asr = [], [], [], []
    for i in range(0, len(val_noisy), batch):
        x, s = val_noisy[i:i + batch].to(device), val_clean[i:i + batch].to(device)
        y, mask, spec = model(x)
        losses.append(float(compressed_spectral_loss(spec * mask, model.stft(s))) * len(x))
        if asr_loss is not None:
            for j in range(0, len(x), 8):  # small chunks: Whisper encoder memory
                asr.append(float(asr_loss(y[j:j + 8], s[j:j + 8])) * len(y[j:j + 8]))
        sdr_in.append(si_sdr(x, s).cpu())
        sdr_out.append(si_sdr(y, s).cpu())
    sdr_in, sdr_out = torch.cat(sdr_in), torch.cat(sdr_out)
    finite = torch.isfinite(sdr_in) & torch.isfinite(sdr_out) & (sdr_in < 60)  # skip clean-only items
    model.train()
    extra = {"val_asr_loss": sum(asr) / len(val_noisy)} if asr_loss is not None else {}
    return {**extra, "val_loss": sum(losses) / len(val_noisy),
            "val_si_sdr_in_db": float(sdr_in[finite].mean()),
            "val_si_sdr_out_db": float(sdr_out[finite].mean()),
            "val_si_sdr_improvement_db": float((sdr_out - sdr_in)[finite].mean())}


def train(cfg: dict, log=print, asr_aware: bool = False) -> Path:
    """Train ClearSpeechNet. With ``asr_aware`` the model is fine-tuned from ``training_asr.init_checkpoint``
    with spectral loss + asr_weight * frozen-Whisper-encoder feature loss (src/asr_loss.py)."""
    tc = {**cfg["training"], **(cfg.get("training_asr", {}) if asr_aware else {})}
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(tc["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    log("Loading training pools into memory ...")
    pools = load_pools(cfg)
    train_sampler = MixtureSampler(pools["speech_train"], pools["noise_train"], tc, seed)
    val_sampler = MixtureSampler(pools["speech_val"], pools["noise_val"], tc, seed + 1)
    val_noisy, val_clean = val_sampler.batch(tc["val_samples"])  # fixed validation set
    log(f"Train utterances: { {k: len(v) for k, v in pools['speech_train'].items()} }, "
        f"val utterances: { {k: len(v) for k, v in pools['speech_val'].items()} }, "
        f"noise files: {len(pools['noise_train'])} train / {len(pools['noise_val'])} val")

    asr_loss, w_asr = None, 0.0
    if asr_aware:
        from .asr_loss import WhisperFeatureLoss
        from .enhancement.clearspeech_net import load_checkpoint

        model, init = load_checkpoint(tc["init_checkpoint"], device)
        model.train()
        for p in model.parameters():
            p.requires_grad_(True)
        asr_loss = WhisperFeatureLoss(tc["whisper_model"], tc["feature_layers"], device)
        w_asr = float(tc["asr_weight"])
        log(f"ASR-aware fine-tuning from {tc['init_checkpoint']} (epoch {init.get('epoch')}), "
            f"Whisper-{tc['whisper_model']} encoder layers {asr_loss.layers} (frozen), weight {w_asr}")
    else:
        model = ClearSpeechNet(**tc["model"]).to(device)
    log(f"ClearSpeechNet parameters: {model.num_parameters():,} on {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    total_steps = tc["max_epochs"] * tc["steps_per_epoch"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc["lr"], total_steps=total_steps, pct_start=0.05)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best = [], float("inf")
    start = time.time()
    hist_path = out_dir / "history.csv"
    for epoch in range(1, tc["max_epochs"] + 1):
        t0, run_loss = time.time(), 0.0
        for _ in range(tc["steps_per_epoch"]):
            x, s = train_sampler.batch(tc["batch_size"])
            x, s = x.to(device), s.to(device)
            spec, clean_spec = model.stft(x), model.stft(s)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                mask = model.estimate_mask(spec)
            loss = compressed_spectral_loss(spec * mask.float(), clean_spec)
            if asr_loss is not None:
                y = model.istft(spec * mask.float(), x.shape[-1])
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    loss = loss + w_asr * asr_loss(y, s)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += float(loss.detach())
        metrics = evaluate(model, val_noisy, val_clean, device, asr_loss=asr_loss)
        metrics["val_total"] = metrics["val_loss"] + w_asr * metrics.get("val_asr_loss", 0.0)
        row = {"epoch": epoch, "train_loss": run_loss / tc["steps_per_epoch"], **metrics,
               "lr": sched.get_last_lr()[0], "epoch_s": time.time() - t0, "elapsed_min": (time.time() - start) / 60}
        history.append(row)
        with open(hist_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            w.writeheader()
            w.writerows(history)
        ckpt = {"model_config": model.config, "state_dict": model.state_dict(), "epoch": epoch, **metrics,
                "training_config": tc, "seed": seed, "trained_at": datetime.now().isoformat(timespec="seconds")}
        torch.save(ckpt, out_dir / "last.pt")
        flag = ""
        if metrics["val_total"] < best:
            best = metrics["val_total"]
            torch.save(ckpt, out_dir / "best.pt")
            flag = "  * best"
        asr_txt = f"  asr {metrics['val_asr_loss']:.4f}" if "val_asr_loss" in metrics else ""
        log(f"epoch {epoch:3d}  train {row['train_loss']:.4f}  val {metrics['val_loss']:.4f}{asr_txt}  "
            f"SI-SDR {metrics['val_si_sdr_in_db']:.2f} -> {metrics['val_si_sdr_out_db']:.2f} dB "
            f"(+{metrics['val_si_sdr_improvement_db']:.2f})  {row['epoch_s']:.0f}s{flag}")
        if row["elapsed_min"] >= tc["max_minutes"]:
            log(f"Time budget of {tc['max_minutes']} min reached after epoch {epoch}.")
            break
    (out_dir / "training_summary.json").write_text(json.dumps({
        "best_val_loss": best, "epochs_run": len(history), "parameters": model.num_parameters(),
        "device": device, "final": history[-1], "best_epoch": min(history, key=lambda r: r["val_total"])["epoch"], "asr_aware": asr_aware,
    }, indent=2), encoding="utf-8")
    return out_dir / "best.pt"
