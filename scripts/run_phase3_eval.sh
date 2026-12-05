#!/usr/bin/env bash
# Phase 3 evaluation: tune v3/v4 mask floors on DEV, then run them on test+dev and rebuild the report.
# Usage: CLEARSPEECH_DATA_DIR=C:/ClearSpeechData bash scripts/run_phase3_eval.sh 2026-12-04_v2
set -euo pipefail
RUN="${1:-2026-12-04_v2}"
PY="${PYTHON:-.venv/Scripts/python}"
export PYTHONIOENCODING=utf-8
"$PY" -u scripts/tune_clearspeech_net.py --method clearspeech_net_v3 --languages en ar --baseline
"$PY" -u scripts/tune_clearspeech_net.py --method clearspeech_net_v4 --languages en ar
"$PY" -u -m src.experiment --languages en ar --parts test dev --methods clearspeech_net_v3 clearspeech_net_v4 \
    --run-name "$RUN" --no-save-audio
"$PY" -u -m src.report --run-name "$RUN"
echo "PHASE3 EVAL DONE"
