"""Tune spectral-gating settings on DEVELOPMENT mixtures only (per language).

Objective: corpus WER pooled over the tuning SNRs (default 10 dB and 0 dB) of the
language's dev mixtures. Test data is never read. Writes configs/tuned_spectral_gating.json
with the full grid results for transparency.

Usage:  python scripts/tune_spectral_gating.py --languages en ar
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.experiment import build_transcriber, run_language_part  # noqa: E402
from src.mixing import condition_name  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/clearspeech.yaml")
    p.add_argument("--languages", nargs="+", default=["en", "ar"])
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    cfg = load_config(a.config, a.set)
    sg = cfg["enhancement"]["spectral_gating"]
    grid = sg["tuning_grid"]
    keys = sorted(grid)
    conditions = [condition_name(s) for s in sg["tuning_snrs_db"]]
    transcriber = build_transcriber(cfg)

    out_path = Path(sg["tuned_params_file"])
    result = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {"languages": {}}
    for language in a.languages:
        trials = []
        for values in itertools.product(*(grid[k] for k in keys)):
            params = {**sg["defaults"], **dict(zip(keys, values))}
            rows = run_language_part(cfg, language, "dev", ["spectral_gating"], transcriber,
                                     conditions=conditions, sg_params=params, show_progress=False)
            ok = [r for r in rows if r["status"] == "ok"]
            err = sum(r["substitutions"] + r["deletions"] + r["insertions"] for r in ok)
            n = sum(r["reference_word_count"] for r in ok)
            trials.append({"params": dict(zip(keys, values)), "dev_wer": err / n, "n_rows": len(ok)})
            print(f"[{language}] {dict(zip(keys, values))} -> dev WER {err / n:.4f}")
        best = min(trials, key=lambda t: t["dev_wer"])
        result["languages"][language] = {
            "tuned_on_part": "dev", "objective": f"corpus WER over {conditions}",
            "best_params": best["params"], "best_dev_wer": best["dev_wer"], "trials": trials,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        print(f"[{language}] best: {best}")
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
