"""Select ClearSpeechNet's mask floor (maximum suppression) on DEVELOPMENT mixtures only.

Objective: corpus WER pooled over the tuning SNRs (default 10 dB and 0 dB), per language.
The trained weights are not changed; only the inference-time floor is chosen.
Writes configs/tuned_clearspeech_net.json with every trial.

Usage:  python scripts/tune_clearspeech_net.py --languages en ar
"""
from __future__ import annotations

import argparse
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
    from src.enhancement import OUR_MODELS
    p.add_argument("--method", default="clearspeech_net", choices=list(OUR_MODELS))
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    cfg = load_config(a.config, a.set)
    cs = cfg["enhancement"][a.method]
    conditions = [condition_name(s) for s in cs["tuning_snrs_db"]]
    transcriber = build_transcriber(cfg)
    enhancers: dict = {}

    out_path = Path(cs["tuned_params_file"])
    result = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {"languages": {}}
    for language in a.languages:
        trials = []
        for floor in cs["tuning_grid"]:
            rows = run_language_part(cfg, language, "dev", [a.method], transcriber, enhancers=enhancers,
                                     conditions=conditions, cs_params={"mask_floor": floor}, show_progress=False)
            ok = [r for r in rows if r["status"] == "ok"]
            err = sum(r["substitutions"] + r["deletions"] + r["insertions"] for r in ok)
            n = sum(r["reference_word_count"] for r in ok)
            trials.append({"params": {"mask_floor": floor}, "dev_wer": err / n, "n_rows": len(ok)})
            print(f"[{language}] mask_floor={floor} -> dev WER {err / n:.4f}", flush=True)
        best = min(trials, key=lambda t: t["dev_wer"])
        result["languages"][language] = {
            "tuned_on_part": "dev", "objective": f"corpus WER over {conditions}",
            "best_params": best["params"], "best_dev_wer": best["dev_wer"], "trials": trials,
            "checkpoint": cs["checkpoint"], "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        print(f"[{language}] best: {best}")
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
