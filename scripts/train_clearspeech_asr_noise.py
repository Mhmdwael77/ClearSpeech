"""Noise-robust ClearSpeech ASR: continue training its LoRA adapter on noisy Arabic speech.

Starts from the current adapter (models/clearspeech_asr/adapter, never modified) and trains the same
LoRA (rank 16, 13.9 M parameters; the Whisper Large-v3 Turbo base stays frozen in fp16) on MASC Arabic
training speech, half of it mixed on the fly with WHAM/MUSAN *training* noise (noise_train.csv,
part=train; the evaluation noises are a disjoint set). Fits a 4 GB GPU: batch 1 + gradient
checkpointing + fp16 autocast, gradient accumulation for the effective batch.

Checkpoint selection uses MASC validation loss (fixed noisy/clean validation mixtures), never FLEURS
dev or test. Evaluate the chosen adapter with scripts/eval_clearspeech_asr.py.

Output (outside the synced project folder by default): <out>/step_XXXX/ adapters, train_log.csv,
val_log.csv, run.json, best.txt. Derived from the ClearSpeech ASR adapter, whose README forbids
publishing: never commit, push or upload these adapters.

    python scripts/train_clearspeech_asr_noise.py --out C:/ClearSpeechData/models/clearspeech_asr_noise_v1
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.dataset import read_manifest  # noqa: E402
from src.noise import read_noise_manifest  # noqa: E402

SR = 16000
MAX_LABEL_TOKENS = 440  # Whisper decoder limit is 448 positions


def read_mono(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError(f"{path}: expected {SR} Hz, got {sr}")
    return x.mean(axis=1)


class NoisyArabic:
    """Full utterances (<= 30 s) with their transcript; with prob 1 - clean_prob mixed with noise."""

    def __init__(self, utts, noises, snr_range, clean_prob, seed):
        self.utts, self.noises = list(utts), list(noises)
        self.snr_lo, self.snr_hi = snr_range
        self.clean_prob = clean_prob
        self.rng = np.random.default_rng(seed)

    def noise_for(self, n: int, rng) -> np.ndarray:
        for _ in range(10):
            path = self.noises[int(rng.integers(0, len(self.noises)))]
            try:
                x = read_mono(path)
            except Exception as exc:
                print(f"[data] unreadable noise {path}: {exc}", flush=True)
                continue
            if len(x) < n:
                x = np.tile(x, int(np.ceil(n / max(len(x), 1))) + 1)
            o = int(rng.integers(0, len(x) - n + 1))
            seg = x[o:o + n]
            if float(np.mean(seg ** 2)) > 1e-10:
                return seg
        return np.zeros(n, np.float32)

    def make(self, speech: np.ndarray, rng, snr: float | None) -> np.ndarray:
        """snr=None -> clean. Random overall level, peak <= 0.99 (as in ClearSpeechNet training)."""
        x = speech.astype(np.float64)
        ps = float(np.mean(x ** 2))
        if snr is not None and ps > 1e-9:
            noise = self.noise_for(len(x), rng).astype(np.float64)
            pn = float(np.mean(noise ** 2))
            if pn > 1e-10:
                x = x + math.sqrt(ps / (pn * 10 ** (snr / 10))) * noise
        k = 10 ** (rng.uniform(-35, -15) / 20) / (math.sqrt(float(np.mean(x ** 2))) + 1e-9)
        peak = float(np.max(np.abs(x))) * k
        if peak > 0.99:
            k *= 0.99 / peak
        return (x * k).astype(np.float32)

    def sample(self):
        while True:
            u = self.utts[int(self.rng.integers(0, len(self.utts)))]
            try:
                speech = read_mono(str(u.audio_path))
            except Exception as exc:
                print(f"[data] unreadable speech {u.audio_path}: {exc}", flush=True)
                continue
            if len(speech) > 30 * SR or not u.reference_text.strip():
                continue
            clean = self.rng.random() < self.clean_prob
            snr = None if clean else float(self.rng.uniform(self.snr_lo, self.snr_hi))
            return self.make(speech, self.rng, snr), u.reference_text, snr


class Prefetcher:
    """Background thread: audio I/O, mixing and feature extraction overlap the GPU step."""

    def __init__(self, data: NoisyArabic, encode, depth: int = 16):
        self.data, self.encode = data, encode
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self.stop.is_set():
            audio, text, snr = self.data.sample()
            item = self.encode(audio, text)
            if item is None:
                continue
            while not self.stop.is_set():
                try:
                    self.q.put((*item, snr), timeout=1)
                    break
                except queue.Full:
                    continue

    def next(self):
        return self.q.get()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--adapter", default="models/clearspeech_asr/adapter")
    p.add_argument("--steps", type=int, default=1000, help="optimizer steps")
    p.add_argument("--accum", type=int, default=8, help="utterances per optimizer step (batch 1 each)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--clean-prob", type=float, default=0.5)
    p.add_argument("--snr", type=float, nargs=2, default=[-5.0, 25.0])
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--val-utts", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--config", default="configs/clearspeech.yaml")
    a = p.parse_args(argv)

    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("step_*")):
        raise SystemExit(f"{out} already has checkpoints; choose a new --out (results are never overwritten)")
    torch.manual_seed(a.seed)
    cfg = load_config(a.config, [])
    e = cfg["clearspeech_asr"]
    from src.clearspeech_asr import default_cache_dir
    cache = e.get("cache_dir") or default_cache_dir()
    adapter = Path(a.adapter) if Path(a.adapter).is_absolute() else ROOT / a.adapter
    mdir = Path(cfg["paths"]["manifests"])

    train_utts = [u for u in read_manifest(mdir / "train_speech_train.csv") if u.language == "ar"]
    val_all = [u for u in read_manifest(mdir / "train_speech_val.csv") if u.language == "ar"]
    noise = read_noise_manifest(mdir / "noise_train.csv")
    noise_train = [n.path for n in noise if n.part == "train"]
    noise_val = [n.path for n in noise if n.part == "train_val"]
    vrng = np.random.default_rng(a.seed + 1)
    val_utts = [val_all[i] for i in sorted(vrng.choice(len(val_all), size=min(a.val_utts, len(val_all)), replace=False))]

    processor = WhisperProcessor.from_pretrained(e["base_model"], revision=e["revision"], cache_dir=cache)
    tok = processor.tokenizer
    tok.set_prefix_tokens(language="ar", task="transcribe", predict_timestamps=False)
    model = WhisperForConditionalGeneration.from_pretrained(e["base_model"], revision=e["revision"],
                                                            torch_dtype=torch.float16, cache_dir=cache)
    start_id = model.config.decoder_start_token_id
    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=True)
    for n, prm in model.named_parameters():
        if "lora_" in n:
            prm.data = prm.data.float()  # trainable LoRA in fp32, frozen base in fp16
    device = "cuda"
    model.to(device)
    model.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [q for q in model.parameters() if q.requires_grad]
    n_train = sum(q.numel() for q in params)

    def encode(audio, text):
        feats = processor.feature_extractor(audio, sampling_rate=SR, return_tensors="np").input_features[0]
        ids = tok(text).input_ids
        if ids and ids[0] == start_id:
            ids = ids[1:]  # the model prepends decoder_start itself when shifting labels
        if len(ids) > MAX_LABEL_TOKENS:
            return None
        return feats.astype(np.float16), np.asarray(ids, dtype=np.int64)

    # fixed validation set: each utterance clean, 10 dB and 0 dB with validation noise
    vdata = NoisyArabic(val_utts, noise_val, a.snr, 0.0, a.seed + 2)
    val_items = []
    for i, u in enumerate(val_utts):
        speech = read_mono(str(u.audio_path))
        for cond, snr in (("clean", None), ("snr10", 10.0), ("snr0", 0.0)):
            item = encode(vdata.make(speech, np.random.default_rng([a.seed, i, 0 if snr is None else int(snr) + 100]), snr),
                          u.reference_text)
            if item is not None:
                val_items.append((cond, *item))

    @torch.no_grad()
    def validate() -> dict:
        model.eval()
        tot: dict[str, list[float]] = {}
        for cond, f, ids in val_items:
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_features=torch.from_numpy(f)[None].to(device),
                             labels=torch.from_numpy(ids)[None].to(device)).loss
            s = tot.setdefault(cond, [0.0, 0])
            s[0] += float(loss) * len(ids)
            s[1] += len(ids)
        model.train()
        res = {c: v[0] / v[1] for c, v in tot.items()}
        res["mean"] = float(np.mean(list(res.values())))
        return res

    run = {"adapter_start": adapter.as_posix(), "base_model": e["base_model"], "revision": e["revision"],
           "trainable_params": n_train, "train_utterances": len(train_utts), "noise_train_files": len(noise_train),
           "val_utterances": len(val_utts), "val_items": len(val_items), **{k: v for k, v in vars(a).items()},
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
           "selection": "lowest mean MASC validation loss (clean, 10 dB, 0 dB); FLEURS dev/test unused"}
    (out / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    (out / "NOTICE.txt").write_text("Derived from the ClearSpeech ASR LoRA adapter, whose README forbids publishing or "
                                    "uploading it. Never commit, push, upload or publish these files.\n", encoding="utf-8")
    print(json.dumps(run, indent=2), flush=True)

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    # linear warmup, then linear decay to 0 at the last step
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / a.warmup if s < a.warmup else max(0.0, (a.steps - s) / max(1, a.steps - a.warmup)))
    scaler = torch.amp.GradScaler()
    data = NoisyArabic(train_utts, noise_train, a.snr, a.clean_prob, a.seed)
    pf = Prefetcher(data, encode)

    v0 = validate()
    print(f"[val] step 0 {v0}", flush=True)
    with open(out / "val_log.csv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow(["step", "clean", "snr10", "snr0", "mean"])
        csv.writer(fh).writerow([0, v0["clean"], v0["snr10"], v0["snr0"], v0["mean"]])
    tlog = open(out / "train_log.csv", "w", newline="", encoding="utf-8")
    tw = csv.writer(tlog)
    tw.writerow(["step", "loss", "lr", "noisy_frac", "seconds"])
    best = (v0["mean"], 0)
    model.train()
    t0 = time.time()
    for step in range(1, a.steps + 1):
        losses, noisy = [], 0
        for _ in range(a.accum):
            f, ids, snr = pf.next()
            noisy += snr is not None
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_features=torch.from_numpy(f)[None].to(device),
                             labels=torch.from_numpy(ids)[None].to(device)).loss / a.accum
            scaler.scale(loss).backward()
            losses.append(float(loss) * a.accum)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        tw.writerow([step, float(np.mean(losses)), sched.get_last_lr()[0], noisy / a.accum, round(time.time() - t0, 1)])
        if step % 10 == 0:
            tlog.flush()
            el = time.time() - t0
            print(f"step {step}/{a.steps} loss {np.mean(losses):.3f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{el / step:.1f}s/step eta {el / step * (a.steps - step) / 60:.0f} min", flush=True)
        if step % a.save_every == 0 or step == a.steps:
            ck = out / f"step_{step:04d}"
            model.save_pretrained(str(ck))
            v = validate()
            with open(out / "val_log.csv", "a", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow([step, v["clean"], v["snr10"], v["snr0"], v["mean"]])
            if v["mean"] < best[0]:
                best = (v["mean"], step)
            (out / "best.txt").write_text(f"step_{best[1]:04d}\n" if best[1] else "start adapter\n", encoding="utf-8")
            print(f"[val] step {step} {v} best={best}", flush=True)
    tlog.close()
    pf.stop.set()
    print(f"TRAINING DONE best={best} -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
