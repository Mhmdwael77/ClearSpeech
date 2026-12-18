"""Evaluate a ClearSpeech ASR adapter on the Arabic v2 mixtures (clean, 20, 10, 0 dB).

Uses the same runner as the result tables (src.experiment.run_language_part): same mixtures, same
normalization, same scoring. Decoding is ClearSpeech ASR's own (beam 5, no web-app guard). Only the
recognizer differs from the published runs, which used Whisper Small; those runs are not touched.

    python scripts/eval_clearspeech_asr.py --adapter models/clearspeech_asr/adapter --tag base --part dev

Outputs (never overwritten; an interrupted run resumes):
    results/experiments/<run>/per_utterance_ar_<part>_<tag>.csv
    results/experiments/<run>/summary_ar_<part>_<tag>.csv   (corpus WER/CER per method x condition)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.clearspeech_asr import ClearSpeechASRTranscriber  # noqa: E402
from src.config import load_config  # noqa: E402
from src.experiment import _key, environment_info, run_language_part  # noqa: E402

RUN = "2026-12-17_clearspeech_asr_noise"


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    ok = rows[rows["status"] == "ok"]
    g = ok.groupby(["method_label", "condition"])
    out = pd.DataFrame({
        "n": g.size(),
        "wer": g.apply(lambda d: (d.substitutions + d.deletions + d.insertions).sum() / d.reference_word_count.sum()),
        "cer": g.apply(lambda d: d.char_errors.sum() / d.reference_char_count.sum()),
    }).reset_index()
    order = {"clean": 0, "snr20": 1, "snr10": 2, "snr0": 3}
    return out.sort_values(["method_label", "condition"], key=lambda s: s.map(order) if s.name == "condition" else s)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adapter", required=True)
    p.add_argument("--extra-adapter", default=None, help="second LoRA merged on top (encoder-distilled adapter)")
    p.add_argument("--tag", required=True, help="name of this adapter in the output files, e.g. base, noise_v1")
    p.add_argument("--part", default="dev", choices=["dev", "test"])
    p.add_argument("--methods", nargs="+", default=["none", "clearspeech_net_v4"])
    p.add_argument("--run-name", default=RUN)
    p.add_argument("--config", default="configs/clearspeech.yaml")
    p.add_argument("--max-utterances", type=int, default=None)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(a.config, [])
    run_dir = Path(cfg["paths"]["results"]) / "experiments" / a.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    e = cfg["clearspeech_asr"]
    adapter = Path(a.adapter)
    adapter = adapter if adapter.is_absolute() else ROOT / adapter
    asr = ClearSpeechASRTranscriber(adapter_dir=adapter, base=e["base_model"], revision=e["revision"],
                                    device=e.get("device", "auto"), cache_dir=e.get("cache_dir"),
                                    extra_adapter=a.extra_adapter)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (run_dir / f"environment_{a.tag}_{a.part}_{stamp}.json").write_text(
        json.dumps(environment_info(asr), indent=2, default=str), encoding="utf-8")
    cfg_path = run_dir / "config.yaml"
    if not cfg_path.is_file():
        with open(cfg_path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)

    out_csv = run_dir / f"per_utterance_ar_{a.part}_{a.tag}.csv"
    previous = pd.read_csv(out_csv, keep_default_na=False).to_dict("records") if out_csv.is_file() else []
    previous = [r for r in previous if r.get("status") == "ok"]
    done = {_key(r) for r in previous}
    rows: list[dict] = []
    enhancers: dict = {}
    for method in a.methods:  # save after every method
        rows += run_language_part(cfg, "ar", a.part, [method], asr, enhancers=enhancers, done=done,
                                  max_utterances=a.max_utterances)
        pd.DataFrame(previous + rows).to_csv(out_csv, index=False, encoding="utf-8")
    df = pd.read_csv(out_csv, keep_default_na=False)
    summary = summarize(df)
    summary.to_csv(run_dir / f"summary_ar_{a.part}_{a.tag}.csv", index=False)
    print(summary.to_string(index=False))
    print(f"errors: {(df['status'] != 'ok').sum()} -> {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
