#!/usr/bin/env bash
set -euo pipefail
PY="${PYTHON:-.venv/Scripts/python}"
export PYTHONIOENCODING=utf-8
"$PY" -u scripts/train_enhancer.py --section training_v3
"$PY" -u scripts/train_enhancer.py --section training_v4
echo "PHASE3 TRAINING DONE"
