"""Train ClearSpeechNet, the project's own speech-enhancement model.

Prerequisite: python scripts/prepare_training_data.py --noise --manifests   (leakage audit must pass)
Usage:        python scripts/train_enhancer.py [--set training.max_minutes=60]
Outputs:      models/clearspeech_net/{best.pt,last.pt,history.csv,training_summary.json}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.training import train  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/clearspeech.yaml")
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--asr-aware", action="store_true",
                   help="fine-tune with the frozen-Whisper-encoder feature loss (config section training_asr)")
    a = p.parse_args(argv)
    cfg = load_config(a.config, a.set)
    audit_path = Path(cfg["paths"]["manifests"]) / "train_audit.json"
    if not audit_path.is_file() or not json.loads(audit_path.read_text(encoding="utf-8")).get("passed"):
        raise SystemExit("Training data leakage audit missing or failed: run scripts/prepare_training_data.py first")
    best = train(cfg, log=lambda m: print(m, flush=True), asr_aware=a.asr_aware)
    print(f"Best checkpoint: {best}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
