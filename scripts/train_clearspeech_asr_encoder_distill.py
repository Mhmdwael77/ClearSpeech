"""noise_v2: noise-robust ClearSpeech ASR by encoder distillation (no transcripts, decoder untouched).

Why: noise_v1 (LoRA trained on MASC transcripts) learned MASC's spelling and was rejected on dev.
Here no transcript is used at all, so no spelling or dialect can leak in:

* teacher = the current ClearSpeech ASR (base + current adapter, merged, frozen), fed CLEAN speech;
* student = the same model + a NEW LoRA on the ENCODER only (decoder has no trainable parameter),
  fed the same speech with noise added (or clean, to anchor clean behaviour);
* loss = MSE between student and teacher encoder outputs on the speech frames.

At step 0 the student equals the teacher exactly (LoRA B = 0). Audio: MASC training speech (audio only)
+ training-only noise; validation: MASC validation speech + train_val noise. FLEURS dev/test unused.
Output (outside the synced folder): <out>/step_XXXX/ (new encoder LoRA only, applied on top of the merged
current adapter), logs, run.json. Never commit, push or upload these adapters.

    python scripts/train_clearspeech_asr_encoder_distill.py --out C:/ClearSpeechData/models/clearspeech_asr_noise_v2
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.dataset import read_manifest  # noqa: E402
from src.noise import read_noise_manifest  # noqa: E402

_spec = importlib.util.spec_from_file_location("_v1", ROOT / "scripts" / "train_clearspeech_asr_noise.py")
_v1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_v1)
NoisyArabic, read_mono = _v1.NoisyArabic, _v1.read_mono  # same on-the-fly mixing as noise_v1

SR, HOP = 16000, 320  # Whisper encoder: one output frame per 20 ms
ENCODER_TARGETS = r"model\.encoder\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|out_proj)|fc1|fc2)"


class Pairs:
    """(noisy-or-clean student input, clean teacher input, speech frames, snr)."""

    def __init__(self, data: NoisyArabic, extract, depth: int = 16):
        self.data, self.extract = data, extract
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        rng = self.data.rng
        while not self.stop.is_set():
            u = self.data.utts[int(rng.integers(0, len(self.data.utts)))]
            try:
                speech = read_mono(str(u.audio_path))
            except Exception as exc:
                print(f"[data] unreadable speech {u.audio_path}: {exc}", flush=True)
                continue
            if len(speech) > 30 * SR or float(np.mean(speech ** 2)) < 1e-8:
                continue
            snr = None if rng.random() < self.data.clean_prob else float(rng.uniform(self.data.snr_lo, self.data.snr_hi))
            level_seed = int(rng.integers(0, 2**31))
            clean = self.data.make(speech, np.random.default_rng(level_seed), None)
            noisy = clean if snr is None else self.data.make(speech, np.random.default_rng(level_seed), snr)
            item = (self.extract(noisy), self.extract(clean), min(1500, math.ceil(len(speech) / HOP) + 5), snr)
            while not self.stop.is_set():
                try:
                    self.q.put(item, timeout=1)
                    break
                except queue.Full:
                    continue

    def next(self):
        return self.q.get()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--adapter", default="models/clearspeech_asr/adapter")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--clean-prob", type=float, default=0.25)
    p.add_argument("--snr", type=float, nargs=2, default=[-5.0, 20.0])
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--val-utts", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--config", default="configs/clearspeech.yaml")
    a = p.parse_args(argv)

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from src.clearspeech_asr import default_cache_dir

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("step_*")):
        raise SystemExit(f"{out} already has checkpoints; choose a new --out (results are never overwritten)")
    torch.manual_seed(a.seed)
    cfg = load_config(a.config, [])
    e = cfg["clearspeech_asr"]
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

    fe = WhisperProcessor.from_pretrained(e["base_model"], revision=e["revision"], cache_dir=cache).feature_extractor
    extract = lambda x: fe(x, sampling_rate=SR, return_tensors="np").input_features[0].astype(np.float16)  # noqa: E731

    # teacher weights = exactly what the app runs: base fp16 + current adapter, merged
    base = WhisperForConditionalGeneration.from_pretrained(e["base_model"], revision=e["revision"],
                                                           torch_dtype=torch.float16, cache_dir=cache)
    merged = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
    merged.config.use_cache = False
    for prm in merged.parameters():
        prm.requires_grad_(False)
    lcfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, bias="none",
                      target_modules=ENCODER_TARGETS)
    model = get_peft_model(merged, lcfg)
    for n, prm in model.named_parameters():
        if "lora_" in n:
            prm.data = prm.data.float()
            assert ".encoder." in n, n  # nothing in the decoder may change
    device = "cuda"
    model.to(device)
    model.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    encoder = model.base_model.model.model.encoder
    params = [q for q in model.parameters() if q.requires_grad]
    n_train = sum(q.numel() for q in params)

    def enc(f: np.ndarray, teacher: bool) -> torch.Tensor:
        x = torch.from_numpy(f)[None].to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            if teacher:
                with torch.no_grad(), model.disable_adapter():
                    return encoder(x).last_hidden_state.float()
            return encoder(x).last_hidden_state.float()

    def loss_fn(s: torch.Tensor, t: torch.Tensor, frames: int) -> torch.Tensor:
        return torch.mean((s[:, :frames] - t[:, :frames]) ** 2)

    vdata = NoisyArabic(val_utts, noise_val, a.snr, 0.0, a.seed + 2)
    val_items = []
    for i, u in enumerate(val_utts):
        speech = read_mono(str(u.audio_path))
        frames = min(1500, math.ceil(len(speech) / HOP) + 5)
        clean = vdata.make(speech, np.random.default_rng([a.seed, i]), None)
        for cond, snr in (("snr10", 10.0), ("snr0", 0.0)):
            noisy = vdata.make(speech, np.random.default_rng([a.seed, i]), snr)
            val_items.append((cond, extract(noisy), extract(clean), frames))
    teacher_cache: dict[int, torch.Tensor] = {}

    @torch.no_grad()
    def validate() -> dict:
        model.eval()
        tot: dict[str, list[float]] = {}
        for k, (cond, fn, fc, frames) in enumerate(val_items):
            if k not in teacher_cache:
                teacher_cache[k] = enc(fc, True)[:, :frames].cpu()
            s = enc(fn, False)[:, :frames].cpu()
            tot.setdefault(cond, []).append(float(torch.mean((s - teacher_cache[k]) ** 2)))
        model.train()
        res = {c: float(np.mean(v)) for c, v in tot.items()}
        res["mean"] = float(np.mean(list(res.values())))
        return res

    run = {"method": "encoder distillation (teacher: current adapter on clean; student: + encoder LoRA on noisy)",
           "adapter_teacher": adapter.as_posix(), "base_model": e["base_model"], "revision": e["revision"],
           "trainable_params": n_train, "lora_targets": ENCODER_TARGETS, "train_utterances": len(train_utts),
           "transcripts_used": False, "noise_train_files": len(noise_train), "val_utterances": len(val_utts),
           **vars(a), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
           "selection": "MASC validation distillation loss; FLEURS dev only for the final accept/reject"}
    (out / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    (out / "NOTICE.txt").write_text("Applied on top of the ClearSpeech ASR LoRA adapter, whose README forbids "
                                    "publishing it. Never commit, push, upload or publish these files.\n", encoding="utf-8")
    print(json.dumps(run, indent=2), flush=True)

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / a.warmup if s < a.warmup else max(0.0, (a.steps - s) / max(1, a.steps - a.warmup)))
    scaler = torch.amp.GradScaler()
    pairs = Pairs(NoisyArabic(train_utts, noise_train, a.snr, a.clean_prob, a.seed), extract)

    v0 = validate()
    print(f"[val] step 0 {v0}", flush=True)
    with open(out / "val_log.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "snr10", "snr0", "mean"])
        w.writerow([0, v0["snr10"], v0["snr0"], v0["mean"]])
    tlog = open(out / "train_log.csv", "w", newline="", encoding="utf-8")
    tw = csv.writer(tlog)
    tw.writerow(["step", "loss", "lr", "noisy_frac", "seconds"])
    best = (v0["mean"], 0)
    model.train()
    t0 = time.time()
    for step in range(1, a.steps + 1):
        losses, noisy = [], 0
        for _ in range(a.accum):
            fn, fc, frames, snr = pairs.next()
            noisy += snr is not None
            t = enc(fc, True)
            s = enc(fn, False)
            loss = loss_fn(s, t, frames) / a.accum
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
            print(f"step {step}/{a.steps} loss {np.mean(losses):.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{el / step:.1f}s/step eta {el / step * (a.steps - step) / 60:.0f} min", flush=True)
        if step % a.save_every == 0 or step == a.steps:
            ck = out / f"step_{step:04d}"
            model.save_pretrained(str(ck))
            v = validate()
            with open(out / "val_log.csv", "a", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow([step, v["snr10"], v["snr0"], v["mean"]])
            if v["mean"] < best[0]:
                best = (v["mean"], step)
            (out / "best.txt").write_text(f"step_{best[1]:04d}\n" if best[1] else "none\n", encoding="utf-8")
            print(f"[val] step {step} {v} best={best}", flush=True)
    tlog.close()
    pairs.stop.set()
    print(f"TRAINING DONE best={best} -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
