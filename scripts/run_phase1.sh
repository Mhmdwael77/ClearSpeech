#!/usr/bin/env bash
# Phase 1 (v2): re-tune ClearSpeechNet mask floors on the 200-utterance DEV sets, then run the
# full experiment (test first, then dev) and build the reports. Resumable: the experiment runner
# skips rows already in the run's CSVs. Usage: bash scripts/run_phase1.sh [run-name]
set -euo pipefail
RUN="${1:-2026-12-04_v2}"
PY="${PYTHON:-.venv/Scripts/python}"
export PYTHONIOENCODING=utf-8
# v1/v2 are archived (archive/README.md); their tuned files live there now.
declare -A TUNED=([clearspeech_net]=archive/clearspeech_net_v1/tuned/clearspeech_net.json
                  [clearspeech_net_asr]=archive/clearspeech_net_v2/tuned/clearspeech_net_asr.json)
for m in clearspeech_net clearspeech_net_asr; do
  if [ ! -f "${TUNED[$m]}" ]; then "$PY" -u scripts/tune_clearspeech_net.py --method "$m" --languages en ar; fi
done
# Phase 1 methods named explicitly (the config default is now the final setup only).
M="none spectral_gating deepfilternet2 resample_control clearspeech_net clearspeech_net_asr"
"$PY" -u -m src.experiment --languages en ar --parts test --methods $M --run-name "$RUN" --no-save-audio
"$PY" -u -m src.report --run-name "$RUN"
"$PY" -u -m src.experiment --languages en ar --parts dev --methods $M --run-name "$RUN" --no-save-audio
"$PY" -u -m src.report --run-name "$RUN"
echo "PHASE1 DONE"
