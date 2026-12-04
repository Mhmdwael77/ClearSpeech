#!/usr/bin/env bash
# Phase 1 (v2): re-tune ClearSpeechNet mask floors on the 200-utterance DEV sets, then run the
# full experiment (test first, then dev) and build the reports. Resumable: the experiment runner
# skips rows already in the run's CSVs. Usage: bash scripts/run_phase1.sh [run-name]
set -euo pipefail
RUN="${1:-2026-12-04_v2}"
PY="${PYTHON:-.venv/Scripts/python}"
export PYTHONIOENCODING=utf-8
for m in clearspeech_net clearspeech_net_asr; do
  f="configs/tuned/v2/${m}.json"
  if [ ! -f "$f" ]; then "$PY" -u scripts/tune_clearspeech_net.py --method "$m" --languages en ar; fi
done
"$PY" -u -m src.experiment --languages en ar --parts test --run-name "$RUN" --no-save-audio
"$PY" -u -m src.report --run-name "$RUN"
"$PY" -u -m src.experiment --languages en ar --parts dev --run-name "$RUN" --no-save-audio
"$PY" -u -m src.report --run-name "$RUN"
echo "PHASE1 DONE"
