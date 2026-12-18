"""ClearSpeech - evaluation entry point of the Docker image (DSAI 456 final submission).

`docker run` calls this script. It trains nothing. It:
  1. loads the saved models: Whisper Small (frozen ASR) and our trained ClearSpeechNet v4 (enhancer);
  2. evaluates them live, on CPU, on a fixed subset of the held-out TEST mixtures (English + Arabic,
     clean / 10 dB / 0 dB), and prints WER / CER next to the numbers recorded in the full run;
  3. prints the full 200-utterance test results recorded in the report;
  4. shows the training curves of ClearSpeechNet v4;
  5. prints an error analysis (substitutions / deletions / insertions, noise categories, worst examples).

Figures and CSVs are written to /app/outputs (mount it with -v to keep them).
Settings: N_UTTS (utterances per language, default 1 so the run stays well under 5 min on a laptop CPU, max 10).
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import logging

logging.disable(logging.WARNING)

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.audio_io import load_audio  # noqa: E402
from src.config import load_config  # noqa: E402
from src.enhancement.clearspeech_net import ClearSpeechNetEnhancer  # noqa: E402
from src.evaluation import score_utterance  # noqa: E402
from src.text_normalization import get_normalizer  # noqa: E402
from src.whisper_baseline import DecodingConfig, WhisperTranscriber  # noqa: E402

SEED = 0
SR = 16_000
CONDITIONS = ["clean", "snr10", "snr0"]
METHODS = {"none": "No enhancement (Whisper Small only)", "clearspeech_net_v4": "Ours: ClearSpeechNet v4 + Whisper Small"}
REPORT = ROOT / "results/experiments/2026-12-04_v2/report"
HISTORY = ROOT / "models/v4/clearspeech_net_v4/history.csv"
OUT = ROOT / "outputs"
LANG_NAME = {"en": "English (LibriSpeech test-clean)", "ar": "Arabic (FLEURS ar_eg test)"}


def banner(title: str) -> None:
    print("\n" + "=" * 78 + f"\n {title}\n" + "=" * 78, flush=True)


def set_seed() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)  # same thread count on every machine -> same float sums
    torch.use_deterministic_algorithms(True, warn_only=True)


def corpus(df: pd.DataFrame) -> pd.Series:
    w = df.reference_word_count.sum()
    return pd.Series({
        "n": len(df),
        "WER %": 100 * (df.substitutions.sum() + df.deletions.sum() + df.insertions.sum()) / w,
        "CER %": 100 * df.char_errors.sum() / df.reference_char_count.sum(),
        "S": df.substitutions.sum(), "D": df.deletions.sum(), "I": df.insertions.sum(), "words": w,
    })


# ----------------------------------------------------------------------------- 1. live evaluation
def live_evaluation(cfg: dict, n_utts: int) -> pd.DataFrame:
    banner("1. Loading the saved models (CPU, no training)")
    dec = dict(cfg["asr"]["decoding"], language="en")
    asr = WhisperTranscriber(model_name="small", device="cpu", decoding=DecodingConfig(**dec), warmup=True)
    print(f"  Whisper Small loaded (frozen, beam={dec['beam_size']}, temperature={dec['temperature']})")
    floors = json.loads((ROOT / "configs/tuned/v2/clearspeech_net_v4.json").read_text(encoding="utf-8"))["languages"]
    enh = ClearSpeechNetEnhancer(checkpoint=ROOT / "models/v4/clearspeech_net_v4/best.pt", device="cpu",
                                 mask_floor=0.8, name="clearspeech_net_v4")
    print(f"  ClearSpeechNet v4 loaded ({enh.model.num_parameters():,} parameters); "
          f"mask floor tuned on DEV: en={floors['en']['best_params']['mask_floor']}, "
          f"ar={floors['ar']['best_params']['mask_floor']}")

    subset = pd.read_csv(ROOT / "docker/data/subset_test.csv", keep_default_na=False)
    keep = []
    for lang in ("en", "ar"):
        ids = list(dict.fromkeys(subset[subset.language == lang].utterance_id))[:n_utts]
        keep += ids
    subset = subset[subset.utterance_id.isin(keep)]

    banner(f"2. Live evaluation on the held-out TEST set ({n_utts} utterances per language x "
           f"{len(CONDITIONS)} conditions x {len(METHODS)} systems)")
    rows = []
    t0 = time.perf_counter()
    for lang in ("en", "ar"):
        normalize = get_normalizer(lang, cfg["evaluation"]["normalization"][lang])
        enh.mask_floor = float(floors[lang]["best_params"]["mask_floor"])
        part = subset[subset.language == lang]
        for i, r in enumerate(part.itertuples(), 1):
            audio = load_audio(ROOT / "docker" / r.audio, SR)
            x = audio if r.method == "none" else enh.enhance(audio)
            res = asr.transcribe_array(x, language=lang)
            ref, hyp = normalize(r.reference_text), normalize(res.text)
            s = score_utterance(ref, hyp)
            rows.append(dict(language=lang, utterance_id=r.utterance_id, condition=r.condition,
                             noise_category=r.noise_category, method=r.method, reference=ref, prediction=hyp,
                             wer=s.wer, recorded_wer=float(r.recorded_wer),
                             same_as_recorded=hyp == r.recorded_prediction,
                             substitutions=s.words.substitutions, deletions=s.words.deletions,
                             insertions=s.words.insertions, reference_word_count=s.words.ref_length,
                             char_errors=s.chars.errors, reference_char_count=s.chars.ref_length))
            print(f"\r  {lang}: {i}/{len(part)} transcriptions  ({time.perf_counter() - t0:5.0f} s)", end="", flush=True)
        print()
    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "live_test_predictions.csv", index=False, encoding="utf-8")

    for lang in ("en", "ar"):
        d = df[df.language == lang]
        print(f"\n  {LANG_NAME[lang]} - live result on this machine")
        tab = d.groupby(["condition", "method"], sort=False).apply(corpus)[["n", "WER %", "CER %"]]
        rec = d.groupby(["condition", "method"], sort=False).apply(
            lambda g: 100 * (g.recorded_wer * g.reference_word_count).sum() / g.reference_word_count.sum())
        tab["recorded WER % (same utts)"] = rec
        print(tab.round(2).to_string())
    same = df.same_as_recorded.mean()
    print(f"\n  Transcripts identical to the recorded full run: {100 * same:.1f}% "
          "(the recorded run used a GPU in fp16; CPU fp32 can change a word in a few files).")
    print(f"  Live evaluation time: {time.perf_counter() - t0:.0f} s")
    return df


# ----------------------------------------------------------------------------- 2. full recorded results
def recorded_results() -> None:
    banner("3. Full TEST results recorded in the report (200 utterances per language, GPU run)")
    for lang in ("en", "ar"):
        t = pd.read_csv(REPORT / f"{lang}_test_main_table.csv")
        piv = (100 * t.pivot_table(index="method", columns="condition", values="wer")).round(2)
        piv = piv[[c for c in ["clean", "snr20", "snr10", "snr0"] if c in piv.columns]]
        order = [m for m in ["none", "spectral_gating", "deepfilternet2", "resample_control", "clearspeech_net_v4"]
                 if m in piv.index]
        print(f"\n  {LANG_NAME[lang]}: WER % by condition")
        print(piv.loc[order].to_string())
        tc = REPORT / f"{lang}_test_target_check.csv"
        if tc.is_file():
            print("  Proposal target (>=10% relative WER reduction, mean of 10 and 0 dB):")
            print(pd.read_csv(tc).to_string(index=False))


# ----------------------------------------------------------------------------- 3. training curves
def training_curves() -> None:
    banner("4. Training curves - ClearSpeechNet v4 (ASR-aware fine-tuning of v3, 20 epochs)")
    h = pd.read_csv(HISTORY)
    cols = ["epoch", "train_loss", "val_loss", "val_si_sdr_improvement_db", "val_whisper_distance", "val_criterion"]
    print(h[cols].round(4).to_string(index=False))
    best = h.loc[h.val_criterion.idxmin()]
    print(f"\n  Best epoch (lowest validation criterion, the saved best.pt): {int(best.epoch)} "
          f"| SI-SDR improvement {best.val_si_sdr_improvement_db:.2f} dB")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(h.epoch, h.train_loss, label="train"); ax[0].plot(h.epoch, h.val_loss, label="validation")
    ax[0].set_title("Loss"); ax[0].legend()
    ax[1].plot(h.epoch, h.val_si_sdr_improvement_db); ax[1].set_title("Validation SI-SDR improvement (dB)")
    ax[2].plot(h.epoch, h.val_whisper_distance); ax[2].set_title("Validation Whisper feature distance")
    for a in ax:
        a.axvline(best.epoch, ls="--", c="grey"); a.set_xlabel("epoch"); a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "training_curves_clearspeech_net_v4.png", dpi=120)
    print(f"  Figure saved: outputs/training_curves_clearspeech_net_v4.png")


# ----------------------------------------------------------------------------- 4. error analysis
def error_analysis(df: pd.DataFrame) -> None:
    banner("5. Error analysis")
    print("  a) Error types in the live run (S = substitutions, D = deletions, I = insertions):")
    t = df.groupby(["language", "condition", "method"], sort=False).apply(corpus)
    print(t[["WER %", "S", "D", "I", "words"]].round(2).to_string())

    print("\n  b) Full test set by noise category (WER %, recorded run):")
    for lang in ("en", "ar"):
        c = pd.read_csv(REPORT / f"{lang}_test_by_noise_category.csv")
        c = c[c.method.isin(METHODS)]
        p = (100 * c.pivot_table(index=["condition", "noise_category"], columns="method", values="wer")).round(2)
        print(f"\n  {LANG_NAME[lang]}\n" + p.to_string())

    print("\n  c) Hallucinated insertions on the full test set (recorded run):")
    for lang in ("en", "ar"):
        c = pd.read_csv(REPORT / f"{lang}_test_insertions.csv")
        c = c[c.method.isin(METHODS)][["condition", "method", "insertions", "insertion_rate", "n_hallucinated"]]
        print(f"\n  {LANG_NAME[lang]}\n" + c.round(4).to_string(index=False))

    print("\n  d) Where enhancement changed the result most (live run, 0 dB):")
    p = df[df.condition == "snr0"].pivot_table(index=["language", "utterance_id"], columns="method",
                                               values="wer", aggfunc="first")
    p["delta"] = p["clearspeech_net_v4"] - p["none"]
    for (lang, uid), r in p.reindex(p.delta.abs().sort_values(ascending=False).index).head(4).iterrows():
        g = df[(df.utterance_id == uid) & (df.condition == "snr0")].set_index("method")
        print(f"\n  [{lang}] {uid}  WER none={100 * r['none']:.0f}%  ours={100 * r['clearspeech_net_v4']:.0f}%")
        print(f"    REF : {g.loc['none', 'reference'][:150]}")
        print(f"    NONE: {g.loc['none', 'prediction'][:150]}")
        print(f"    OURS: {g.loc['clearspeech_net_v4', 'prediction'][:150]}")


def main() -> int:
    start = time.perf_counter()
    set_seed()
    n_utts = max(1, min(10, int(os.environ.get("N_UTTS", "1"))))
    cfg = load_config("configs/clearspeech.yaml")
    banner("ClearSpeech - does speech enhancement help Whisper in noise? (DSAI 456, Zewail City)")
    print(f"  CPU only | seed {SEED} | torch {torch.__version__} | GPU available: {torch.cuda.is_available()}")
    df = live_evaluation(cfg, n_utts)
    recorded_results()
    training_curves()
    error_analysis(df)
    banner(f"Done in {time.perf_counter() - start:.0f} s. Outputs in /app/outputs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
