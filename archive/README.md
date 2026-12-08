# Archived ClearSpeechNet versions (v1, v2, v3)

The project's final setup uses **one** ClearSpeechNet: **v4** (`models/v4/clearspeech_net_v4/`, method key
`clearspeech_net_v4`). It was chosen on the **English dev set only**, by the objective fixed before tuning
(corpus WER over the 10 dB and 0 dB dev mixtures, at each version's dev-tuned mask floor):

| Version | Mask floor (EN) | English dev WER, 10 + 0 dB |
|---|---|---|
| No enhancement | — | 10.73% |
| v1 | 0.4 | 10.56% |
| v2 | 0.6 | 10.41% |
| v3 | 0.8 | 10.47% |
| **v4** | 0.8 | **10.34%** |

v1–v3 were moved here, not deleted. Nothing in them was changed.

## What is here

| Folder | Version | What it is |
|---|---|---|
| `clearspeech_net_v1/` | v1 (`clearspeech_net`) | Pilot model: 2.25 h training data, spectral loss. `best.pt`, `last.pt` (checkpoints), `history.csv`, `train.log`, `training_summary.json`. |
| `clearspeech_net_v1/tuned/` | v1 | Dev-tuned mask floors: `clearspeech_net.json` (200-utterance dev sets), `pilot_clearspeech_net.json` (20-utterance pilot dev sets). |
| `clearspeech_net_v2/` | v2 (`clearspeech_net_asr`) | v1 fine-tuned with the ASR-aware (frozen Whisper-encoder) loss, pilot data. Checkpoints, history, logs, summary; `train_lr3e-4.log` / `history_lr3e-4.csv` = the destabilised first attempt (learning rate 3e-4). |
| `clearspeech_net_v2/tuned/` | v2 | `clearspeech_net_asr.json` (200-utterance dev), `pilot_clearspeech_net_asr.json` (pilot dev). |
| `clearspeech_net_v3/` | v3 (`clearspeech_net_v3`) | Spectral loss on the 50 h set (LibriSpeech 24.9 h + MASC 25.0 h, WHAM! + MUSAN noise). Checkpoints, history, summary. v4 was fine-tuned from `best.pt` here. |
| `clearspeech_net_v3/tuned/` | v3 | `clearspeech_net_v3.json` (200-utterance dev). |

Checkpoints (`*.pt`) are kept on disk but are not in git (same rule as `models/**/*.pt`); everything else is
tracked, so `git log --follow archive/<file>` shows where each file came from.

## Original locations

| Archived path | Was |
|---|---|
| `clearspeech_net_v1/*` | `models/clearspeech_net/*` |
| `clearspeech_net_v1/tuned/clearspeech_net.json` | `configs/tuned/v2/clearspeech_net.json` |
| `clearspeech_net_v1/tuned/pilot_clearspeech_net.json` | `configs/tuned_clearspeech_net.json` |
| `clearspeech_net_v2/*` | `models/clearspeech_net_asr/*` |
| `clearspeech_net_v2/tuned/clearspeech_net_asr.json` | `configs/tuned/v2/clearspeech_net_asr.json` |
| `clearspeech_net_v2/tuned/pilot_clearspeech_net_asr.json` | `configs/tuned_clearspeech_net_asr.json` |
| `clearspeech_net_v3/*` | `models/v3/clearspeech_net_v3/*` |
| `clearspeech_net_v3/tuned/clearspeech_net_v3.json` | `configs/tuned/v2/clearspeech_net_v3.json` |

## What stays elsewhere, unchanged

- **Result tables.** Their rows remain in `results/experiments/2026-12-04_v2/` and `results/experiments/pilot/`
  (per-utterance CSVs and reports). The tables were not edited or re-run; the web app simply does not show
  the archived versions.
- **Code.** `src/enhancement/clearspeech_net.py`, `src/training.py`, `src/training_v2.py`, `src/asr_loss.py`
  and the config sections `enhancement.clearspeech_net`, `enhancement.clearspeech_net_asr`,
  `enhancement.clearspeech_net_v3`, `training`, `training_asr`, `training_v3` are kept; they now point here.
- **Pilot training data** (used only by v1/v2): `$CLEARSPEECH_DATA_DIR/train/` (outside the repo, untouched).

## Using an archived version again

```bash
# evaluate it (rows are added to the run's CSVs; existing rows are skipped)
python -m src.experiment --languages en --parts dev --methods clearspeech_net_v3 --run-name <run>
# show it in the app/demo instead of v4: set in configs/clearspeech.yaml
#   app_clearspeech_net: clearspeech_net_v3
```

To restore the old layout completely, move each item back to the path in the table above (or check out the
commit before the archive commit) and point the config's `checkpoint` / `tuned_params_file` entries back.
