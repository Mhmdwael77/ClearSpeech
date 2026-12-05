#!/usr/bin/env bash
# Phase 3: train v3 (spectral recipe, 50 h) then v4 (ASR-aware fine-tune of v3), both resumable from last.pt.
# Usage: CLEARSPEECH_DATA_DIR=C:/ClearSpeechData bash scripts/run_phase3.sh
set -euo pipefail
PY="${PYTHON:-.venv/Scripts/python}"
export PYTHONIOENCODING=utf-8
"$PY" -u scripts/train_enhancer.py --section training_v3
"$PY" -u scripts/train_enhancer.py --section training_v4
echo "PHASE3 TRAINING DONE"
