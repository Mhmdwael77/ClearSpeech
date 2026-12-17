# Reproducing the v2 study (200-utterance evaluation, 50 h training, v3/v4)

All commands run from the project root in Git Bash with the project venv. Every step is seeded,
resumable and writes versioned outputs; nothing earlier is overwritten. Large data lives outside
OneDrive, so set the data root first (paths stored as `data/...` resolve to it):

```bash
export CLEARSPEECH_DATA_DIR=C:/ClearSpeechData   # Windows: also set as a user environment variable
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python
```

## 0. Environment

```bash
python -m venv .venv && $PY -m pip install -r requirements.txt
$PY -m pytest -q -m ""          # full suite incl. the model tests (needs the data below)
```

## 1. Phase 1: evaluation data (about 1.6 GB of downloads)

```bash
$PY scripts/prepare_noise.py                            # MUSAN noise mirror; the v2 noise.csv is the pilot noise.csv copied unchanged
$PY scripts/prepare_eval_v2.py --download --extract     # LibriSpeech dev/test-clean + FLEURS ar_eg dev/test, pinned revisions
$PY scripts/build_manifests.py                          # 200 utt per split: EN 40 spk x 5, AR sentence-balanced; audits
$PY scripts/make_mixtures.py                            # clean / 20 / 10 / 0 dB, seeded, SNR verified
```

## 2. Phase 1: tuning on DEV only

```bash
$PY scripts/tune_spectral_gating.py --languages en ar                       # -> configs/tuned/v2/spectral_gating.json
$PY scripts/tune_clearspeech_net.py --method clearspeech_net     --languages en ar
$PY scripts/tune_clearspeech_net.py --method clearspeech_net_asr --languages en ar
# Arabic floor grid extended to the identity end, with the no-enhancement dev WER stored for comparison:
$PY scripts/tune_clearspeech_net.py --method clearspeech_net     --languages ar --grid 0.9 1.0 --merge --baseline
$PY scripts/tune_clearspeech_net.py --method clearspeech_net_asr --languages ar --grid 0.9 1.0 --merge
```

## 3. Phase 1: experiment + report

```bash
bash scripts/run_phase1.sh 2026-12-04_v2       # test then dev, all methods, both languages; then the report
# equivalent: $PY -m src.experiment --languages en ar --parts test dev --run-name 2026-12-04_v2 --no-save-audio
$PY -m src.report --run-name 2026-12-04_v2     # main table with CIs, insertions/hallucinations, sensitivity, dev-vs-test
```

When a method is re-tuned, its old rows are moved aside (never deleted) and only those rows are recomputed:

```bash
$PY scripts/supersede_rows.py --run-name 2026-12-04_v2 --method spectral_gating --languages ar --parts test dev --reason pilot_dev_tuning
$PY -m src.experiment --languages ar --parts test dev --methods spectral_gating --run-name 2026-12-04_v2 --no-save-audio
```

## 4. Phase 2: training data (about 6 GB stored; MASC streams up to 13 GB without storing the archives)

```bash
$PY scripts/prepare_training_v2.py --librispeech --wham --masc --hours 25   # resumable shard by shard
$PY scripts/prepare_training_v2.py --manifests                              # train/val manifests + separation audit
```

The audit (`$CLEARSPEECH_DATA_DIR/manifests/v2/train_audit.json`, copy in `results/data_audit_v2/`) must
report `"passed": true`.

## 5. Phase 3: train v3 and v4 (4 GB GPU; AMP; resumable from last.pt)

```bash
bash scripts/run_phase3.sh      # = train_enhancer.py --section training_v3, then --section training_v4
bash scripts/run_phase3_eval.sh 2026-12-04_v2   # = the four commands below (grid 0.2-1.0)
$PY scripts/tune_clearspeech_net.py --method clearspeech_net_v3 --languages en ar --baseline
$PY scripts/tune_clearspeech_net.py --method clearspeech_net_v4 --languages en ar
$PY -m src.experiment --languages en ar --parts test dev --methods clearspeech_net_v3 clearspeech_net_v4 \
    --run-name 2026-12-04_v2 --no-save-audio
$PY -m src.report --run-name 2026-12-04_v2
```

## 6. ClearSpeech ASR (Arabic recognizer of the app; never re-trained or published here)

```bash
$PY -m pip install "transformers==5.8.0" "peft==0.21.2" accelerate   # torch unchanged; see results/env/
mkdir -p models/clearspeech_asr && cp -r <ClearSpeech ASR source folder>/adapter models/clearspeech_asr/   # git-ignored: never commit or upload
# base model, pinned, cached outside OneDrive (about 1.6 GB, resumable):
$PY -c "from huggingface_hub import snapshot_download as s; s('openai/whisper-large-v3-turbo', revision='41f01f3fe87f28c78e2fbf8b568835947dd65ed9', cache_dir='C:/ClearSpeechData/hf_cache')"
$PY -m pytest -q tests/test_clearspeech_asr.py
```

The result tables are NOT re-run with ClearSpeech ASR: `src.experiment` keeps Whisper Small for both languages.
ClearSpeechNet v1-v3 are archived (`archive/README.md`); the default method list is the final setup, so the
Phase 1 script names its methods explicitly.

## 7. Demos

```bash
$PY -m src.api        # web app (frontend/): baselines -> Whisper Small; ours = ClearSpeechNet v4 + Whisper Small (EN) / ClearSpeech ASR (AR)
$PY -m src.app        # Gradio demo, same routing
```
