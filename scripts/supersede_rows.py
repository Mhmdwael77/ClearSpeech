"""Move one method's rows out of a run's per-utterance CSVs so they can be re-run (e.g. after re-tuning).

Nothing is deleted: the removed rows are written to
results/experiments/<run>/superseded/<method>_<language>_<part>_<reason>.csv
and the experiment runner then recomputes only the missing rows (it skips rows already present).

Usage:  python scripts/supersede_rows.py --run-name 2026-12-04_v2 --method spectral_gating \
            --languages ar --parts test dev --reason pilot_dev_tuning
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/clearspeech.yaml")
    p.add_argument("--run-name", required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--languages", nargs="+", required=True)
    p.add_argument("--parts", nargs="+", required=True)
    p.add_argument("--reason", required=True, help="short tag stored in the superseded file name")
    a = p.parse_args(argv)
    run_dir = Path(load_config(a.config)["paths"]["results"]) / "experiments" / a.run_name
    sup = run_dir / "superseded"
    sup.mkdir(exist_ok=True)
    for lang in a.languages:
        for part in a.parts:
            f = run_dir / f"per_utterance_{lang}_{part}.csv"
            df = pd.read_csv(f, keep_default_na=False)
            out = sup / f"{a.method}_{lang}_{part}_{a.reason}.csv"
            if out.exists():
                raise FileExistsError(f"{out} exists: refusing to overwrite superseded rows")
            moved = df[df.method == a.method]
            moved.to_csv(out, index=False, encoding="utf-8")
            df[df.method != a.method].to_csv(f, index=False, encoding="utf-8")
            print(f"{lang}/{part}: moved {len(moved)} {a.method} rows -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
