# ClearSpeech

**Does speech enhancement improve Whisper Small transcription in noise - for English and Arabic?**

DSAI 456 Speech Recognition project (Zewail City). ClearSpeech is a controlled, reproducible
comparison of a frozen, pretrained **Whisper Small** on clean speech, on speech mixed with MUSAN
noise at 20/10/0 dB SNR, and on that noisy speech after **Spectral Gating**, **DeepFilterNet2**,
or a **16 kHz -> 48 kHz -> 16 kHz resampling-only control**. English and Arabic are run through the
same design and are always reported separately.

## Final setup

In the app and demo, the baselines (original, spectral gating, DeepFilterNet2) are always transcribed by the
frozen Whisper Small. "Ours" is our full pipeline:

| Language | Ours: front-end | Ours: recognizer |
|---|---|---|
| English | ClearSpeechNet **v4**, chosen on the English dev set | Whisper Small, frozen |
| Arabic | ClearSpeechNet **v4** | **ClearSpeech ASR**: Whisper Large-v3 Turbo **fine-tuned** with a LoRA adapter (rank 16) on Egyptian Arabic (diary recordings + MGB-3) |

In Arabic, "ours" therefore changes the enhancer *and* the recognizer, so its gain over the baselines mixes both
effects.

* **All result tables (English and Arabic) were measured with Whisper Small** by `src.experiment` and were
  **not** re-run with ClearSpeech ASR. ClearSpeech ASR's own numbers (MGB-3 test, from its README): 30.53% WER / 15.53% CER,
  vs 45.95% / 26.51% for Whisper Large-v3 Turbo without the adapter.
* ClearSpeech ASR is loaded exactly as its `transcribe.py` does (base `openai/whisper-large-v3-turbo` @ `41f01f3f` +
  `PeftModel.from_pretrained(adapter).merge_and_unload()`, fp16 on GPU) and decoded with `language="ar"`,
  `task="transcribe"`, `num_beams=5`, `do_sample=False`, no timestamps, one 30 s window (the app warns for longer
  Arabic audio). Code: `src/clearspeech_asr.py`; routing by role and language: `src/asr_router.py` (one recognizer on the 4 GB GPU
  at a time).
* **The ClearSpeech ASR adapter must never be published or uploaded** (its README: volunteer recordings + MGB-3).
  It lives in `models/clearspeech_asr/adapter/`, which is git-ignored; copy it there from the model's source folder.
* ClearSpeechNet v1-v3 are archived in `archive/` (see `archive/README.md`), still loadable.

## Pipeline (experiments: every result table)

```
speech manifest (EN: LibriSpeech | AR: Common Voice / FLEURS pilot)
        │                         MUSAN noise (dev/test files disjoint)
        └──────────────► mixing (clean, 20, 10, 0 dB; seeds, offsets, gains logged)
                                   │
          ┌──────────────┬─────────┴─────┬────────────────┬─────────────────┐
        none      spectral gating   DeepFilterNet2   resample-only (16→48→16k)
          └──────────────┴───────┬───────┴────────────────┴─────────────────┘
                     Whisper Small (frozen, task=transcribe, language=en|ar, fixed decoding)
                                 │
            language-specific normalization → corpus WER/CER, S/D/I,
            paired-bootstrap 95% CI, relative WER reduction, timing / RTF
```

## Repository layout

```
configs/clearspeech.yaml        all experiment settings (paths, subsets, SNRs, decoding, enhancement, normalization)
configs/tuned_spectral_gating.json   spectral-gating settings selected on DEV data (generated)
scripts/
  prepare_librispeech_sample.py stream multi-speaker subsets of official LibriSpeech partitions
  prepare_arabic.py             FLEURS ar_eg pilot pool, or convert a local Common Voice Arabic release
  prepare_noise.py              select MUSAN noise files, disjoint dev/test, noise manifest + audit
  build_manifests.py            seeded speaker-balanced pilot manifests + dev/test separation audit
  make_mixtures.py              clean + 20/10/0 dB mixtures with full metadata
  tune_spectral_gating.py       grid search on DEV mixtures only
src/
  audio_io.py                   load / save / resample (one resampler for all paths)
  dataset.py                    unified Utterance record, LibriSpeech / Common Voice / FLEURS readers, manifests, audits
  noise.py                      MUSAN inventory, categories, file-disjoint split
  mixing.py                     SNR mixing, clipping prevention, SNR verification, mixture manifest
  enhancement/                  base interface, spectral_gating, deepfilternet (DeepFilterNet2), resampling control,
                                clearspeech_net (OUR model)
  training.py                   on-the-fly mixing sampler + training loop for ClearSpeechNet
  whisper_baseline.py           frozen Whisper Small wrapper (device fallback, timing, error handling)
  text_normalization.py         English + Arabic normalizers (configurable)
  evaluation.py                 corpus WER/CER from counts, bootstrap CIs, paired bootstrap, relative reduction
  experiment.py                 runs every mixture x method, writes per-utterance CSV (resumable)
  report.py                     per-language tables, comparisons, target check, figures
  app.py                        bilingual Gradio demo (+ shared analyze() logic)
  api.py                        FastAPI backend for the web frontend
frontend/                       web UI (index.html, styles.css, app.js)
tests/                          unit + integration tests (pytest)
data/                           generated: samples, manifests, mixtures, enhanced audio (not hand-edited)
results/experiments/<run>/      per-utterance CSVs, config + environment snapshot, report/
```

## Installation

Tested on Windows 11, Python 3.11, NVIDIA RTX 3050 Ti Laptop (4 GB), CUDA 12.6, FFmpeg 8.1.

```bash
python -m venv .venv            # this repo used: python -m venv --system-site-packages .venv (re-uses a working CUDA torch)
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu126   # skip if a CUDA torch is already available
pip install -r requirements.txt
pip install --no-deps deepfilternet==0.5.6 deepfilterlib==0.5.6
```

Notes
* **DeepFilterNet + torchaudio.** `deepfilternet 0.5.6` imports `torchaudio` only in its `df.io`
  helper module. torchaudio stops at 2.11, so there is no build for torch 2.14. ClearSpeech registers a
  stand-in `df.io` before importing DeepFilterNet, because inference never calls it. If torchaudio is
  installed, the real module is used.
* **numba / coverage.** If an old `coverage` (<7.6) is installed, `import whisper` fails inside numba.
  Install `coverage>=7.6`.
* Whisper Small (≈460 MB) and DeepFilterNet2 are downloaded on first use to `~/.cache/whisper` and the
  DeepFilterNet cache.
* FFmpeg is only needed by the Gradio demo, for upload formats that libsndfile cannot read (e.g. webm).

## Data setup (pilot)

```bash
# English: 10 speakers x 1 chapter from each official partition (streamed, partial download)
python scripts/prepare_librispeech_sample.py --split dev-clean  --max-speakers 10
python scripts/prepare_librispeech_sample.py --split test-clean --max-speakers 10
# Arabic: FLEURS ar_eg pilot pool (40 clips per split)
python scripts/prepare_arabic.py --source fleurs --pool-size 40
# Noise: MUSAN noise files, 6 per category per part, dev/test disjoint
python scripts/prepare_noise.py
# Manifests (20 utterances per language/part) + separation audits, then mixtures
python scripts/build_manifests.py --languages en ar
python scripts/make_mixtures.py --languages en ar --parts dev test
```

To scale up, increase `pilot_utterances_per_part` (and `--max-speakers` / `--pool-size`) in
`configs/clearspeech.yaml`. Every step is seeded (`seed: 0`).

### Datasets, versions and licences

| Role | Dataset | Version used | Licence | Notes |
|---|---|---|---|---|
| English speech | LibriSpeech (OpenSLR 12) | official `dev-clean`, `test-clean` | CC BY 4.0 | speaker IDs available. Dev and test speakers are disjoint (audited) |
| Arabic speech (target) | Mozilla Common Voice Arabic 27.0 | **not available locally** | CC0-1.0 | Distributed only via Mozilla Data Collective (account + API key). Loader implemented and tested on fixtures |
| Arabic speech (pilot stand-in) | FLEURS `ar_eg` (google/fleurs) | HF revision `70bb2e84b976` | CC BY 4.0 | official dev/test splits. **No speaker IDs**, so speaker overlap cannot be audited. Sentence overlap is audited (none) |
| Noise | MUSAN noise (OpenSLR 17) via HF mirror `FluidInference/musan` | revision `3edcfdf89b56` | Public domain (free-sound) | mirror lacks MUSAN `speech/`, so the interfering-speech category needs a local full MUSAN copy |

**Using Common Voice Arabic once downloaded.** Extract the official release, then:

```bash
python scripts/prepare_arabic.py --source common_voice --cv-root data/raw/cv-corpus-27.0-<date>/ar
python scripts/build_manifests.py --languages ar --set languages.ar.dataset=common_voice \
    languages.ar.source_root=data/samples/common_voice_ar \
    languages.ar.common_voice_root=data/raw/cv-corpus-27.0-<date>/ar
```

Only clips listed in `validated.tsv` that are also in the official `dev.tsv` / `test.tsv` are used. `client_id` is
kept as the speaker ID, so the speaker separation audit becomes meaningful.

**Interfering speech.** Download the full MUSAN, then set `noise.source: musan_local`,
`noise.musan_local_root: <dir>` and add `speech` to `noise.categories`.

## Running experiments

```bash
python scripts/tune_spectral_gating.py --languages en ar                 # DEV only
python -m src.experiment --languages en ar --parts dev  --run-name pilot   # all methods x conditions
python -m src.experiment --languages en ar --parts test --run-name pilot   # after settings are frozen
python -m src.report --run-name pilot                                      # tables + figures
```

Each run writes `results/experiments/<run>/per_utterance_<lang>_<part>.csv` with one row per
(mixture x method) and these columns:

| Group | Columns |
|---|---|
| Item | language, dataset, split, utterance_id, speaker_id |
| Condition | noise_category, noise_id, condition / snr_db |
| Method | method, enhancement_params (+ provenance) |
| Transcripts | reference_text, predicted_text, normalized texts |
| Errors | WER, CER, S/D/I/hits, reference word/char counts |
| Timing | enhancement_time_s, asr_time_s, processing_time_s, rtf |
| Model and audio | Whisper checkpoint name/URL/SHA-256, clean_path, mixture_path, processed_path, status/error |

The run directory also stores `config.yaml` and `environment.json`. `report/` holds per-language summary,
comparison, noise-category and target-check CSVs, `report.md` and WER-vs-SNR figures.

### Web app (recommended)

```bash
python -m src.api            # then open http://127.0.0.1:8000
```

A FastAPI backend (`src/api.py`) serves the frontend in `frontend/` (plain HTML/CSS/JS, no build step).
The interface works in English and Arabic (full RTL) and has light and dark modes. It has three sections:

* **Try it.** Upload or record audio, choose English or Arabic, and listen to the original, spectral-gated
  and DeepFilterNet2 versions side by side, each with its Whisper transcript and timing. If you enter a
  reference transcript, you also get WER/CER and a word-level error highlight (missing, extra and
  substituted words). Without a reference, no accuracy numbers are shown.
* **Results.** Pick a run, language and split. The page shows headline figures, a WER-vs-SNR chart with 95%
  CIs (hover tooltips, keyboard access, table view), the paired-bootstrap change against un-enhanced audio,
  the proposal-target check, the noise-category breakdown, and sentence examples comparing every pipeline.
  Languages are never pooled.
* **How it works.** The pipeline step by step, with values read from the live config: datasets and audits,
  noise split, SNRs, tuned spectral-gating settings, decoding settings, normalization switches and the
  integrity rules.

The models load on the first transcription request. Requests share the GPU one at a time. The server
listens on 127.0.0.1 only; set `CLEARSPEECH_HOST` / `CLEARSPEECH_PORT` to change this. API docs are at
`/api/docs`.

### Gradio demo

```bash
python -m src.app
```

The demo lets you upload or record audio and choose English or Arabic. You can listen to the original,
spectral-gated and DeepFilterNet2 outputs and compare their Whisper transcripts. WER/CER appear only when
you type a reference transcript.

## Methodology details

* **ASR.** Pretrained `small` checkpoint (SHA-256 `9ecf7799…e794`), weights frozen (`requires_grad=False`,
  `eval()`), the same loaded model for every condition and both languages. Decoding is fixed:
  `task=transcribe`, `language` set explicitly to `en` or `ar`, `temperature=0.0` with no fallback,
  `beam_size=5`, `condition_on_previous_text=False`, and fp16 on CUDA.
  Audio longer than 30 s is handled by Whisper's sliding window.
* **Mixing.** Each utterance gets one noise file and one random offset, drawn from a seed of
  (`seed`, crc32(utterance_id)). That segment is reused at every SNR, so SNR conditions differ only in gain.
  SNR is the power ratio over the whole utterance. If the peak exceeds 0.99, speech and noise are scaled
  together; this avoids clipping and leaves the SNR unchanged. The achieved SNR is checked against the
  target (tolerance 0.05 dB). Noise categories are assigned round-robin. Dev mixtures use only dev noise
  files and test mixtures only test files.
* **Spectral gating.** `noisereduce` 3.0.3. The noise profile is estimated from the noisy signal itself,
  with no oracle noise. `stationary` and `prop_decrease` are selected per language by corpus WER on DEV
  mixtures at 10 and 0 dB. Test runs refuse parameters that were not tuned on dev.
* **DeepFilterNet2.** Official `DeepFilterNet2` checkpoint (deepfilternet 0.5.6). The model's sample rate
  is checked to be 48 kHz. The path is 16 → 48 kHz → enhance → 16 kHz, using the same soxr-HQ resampler
  as the resampling-only control, and enhancement time is measured with CUDA synchronisation.
* **Enhancement on clean speech.** Enhancers are also applied to clean speech, to measure whether they
  hurt clean audio (`enhancement.enhance_clean`).

### Text normalization (applied identically to references and predictions)

**English**
1. NFKC.
2. Curly quotes are mapped to `'`.
3. Lower-case.
4. Punctuation becomes a space; word-internal apostrophes are kept.
5. Whitespace is collapsed.

Whisper's English normalizer (spelling, number standardisation) is available as the `whisper_en`
normalizer but is not the default. Spelling variants such as "foetus" vs "fetus" therefore count as errors.

**Arabic** (`src/text_normalization.py`; each step can be switched in `evaluation.normalization.ar`)
1. NFKC, which folds presentation forms.
2. Tatweel removed.
3. Diacritics removed: U+064B–065F, dagger alef, Quranic marks.
4. Arabic-Indic digits become ASCII.
5. Arabic and Latin punctuation becomes a space.
6. Whitespace is collapsed.

Orthographic merges (أ/إ/آ → ا, ى → ي, ة → ه) are **off by default**, so different spelling forms are never
silently merged. They can be enabled and reported as a separate setting.

### Metrics

* **WER and CER.** Corpus-level: (ΣS + ΣD + ΣI) / ΣN_ref from aggregated jiwer counts, never a mean of
  utterance WERs. CER counts spaces.
* **Relative WER reduction.** Defined as (WER_noisy − WER_enhanced) / WER_noisy at the same condition.
  Negative values (degradation) are reported as they are.
* **Confidence intervals.** 95% intervals come from a bootstrap over utterances (1000 resamples). The
  comparisons use a paired bootstrap, with the same resampled utterances for both systems.
* **Timing.** Enhancement time, ASR time and real-time factor (processing time ÷ audio duration).
* **Proposal target.** At least 10% relative WER reduction, averaged over 10 dB and 0 dB, per language on
  the held-out test set. This is a target, not a guaranteed result.

## ClearSpeechNet: our own enhancement model

Alongside the two off-the-shelf enhancers, the project trains its **own** speech-enhancement network
and evaluates it in exactly the same pipeline (method `clearspeech_net`).

**Model** (`src/enhancement/clearspeech_net.py`)
* Works directly at 16 kHz, Whisper's rate, so no resampling is needed.
* STFT (n_fft 512, hop 128), normalised log-power, then Linear, LayerNorm and PReLU.
* A 2-layer bidirectional GRU (hidden 192) feeds a Linear layer with a sigmoid, giving a time-frequency mask.
* The mask is applied to the noisy STFT, which is then inverted with the noisy phase. The model has about 1.3 M parameters.
* An inference-time **mask floor** caps how much is suppressed; strong suppression removes cues that ASR
  needs. The floor is chosen per language on **dev** WER (`scripts/tune_clearspeech_net.py`); the weights are
  not changed.

**Training data** (`scripts/prepare_training_data.py`). None of it overlaps with evaluation data.
* **English:** LibriSpeech `train-clean-100` subset. Its speakers are disjoint from dev-clean/test-clean (audited).
* **Arabic:** FLEURS `ar_eg` train clips, taken in archive order. Their sentences are disjoint from the FLEURS
  dev/test sentences (audited).
* **Noise:** MUSAN noise files that are not in the dev/test noise manifest (audited).
* **Validation:** held out from the *training* pool: whole English speakers, whole Arabic sentences, whole noise
  files. Dev and test are never used for training or checkpoint selection.

**Training** (`src/training.py`, `scripts/train_enhancer.py`)
* Mixtures are made on the fly: 4 s crops, SNR drawn uniformly from −5 to 25 dB, 10% clean samples (so the
  model learns to leave clean speech alone), random level.
* Each language is sampled with probability ½.
* Loss: compressed spectral loss (0.7 × magnitude + 0.3 × complex, exponent 0.3).
* Optimiser: AdamW with a one-cycle learning-rate schedule, mixed precision, a fixed seed, and a 45-minute time limit.
* The best checkpoint is chosen by validation loss. Validation SI-SDR improvement is logged in
  `archive/clearspeech_net_v1/history.csv` (v1 is archived).

```bash
python scripts/prepare_librispeech_sample.py --split train-clean-100 --max-speakers 30 --max-utts-per-chapter 30 --out-root data/train
python scripts/prepare_arabic.py --source fleurs --splits train --selection archive_order --pool-size 300 --max-per-sentence 2 --out-root data/train/fleurs_ar_eg
python scripts/prepare_training_data.py --noise --manifests     # fails on any leakage / missing language
python scripts/train_enhancer.py
python scripts/tune_clearspeech_net.py --languages en ar       # DEV only
python -m src.experiment --languages en ar --parts dev test --methods clearspeech_net --run-name pilot
python -m src.report --run-name pilot
```

## Pilot results (run `pilot`, 20 utterances per language/part)

Full tables, confidence intervals, noise-category breakdowns and figures are in
`results/experiments/pilot/report/report.md`. The spectral-gating settings were tuned on DEV
(`configs/tuned_spectral_gating.json`): EN `stationary=True, prop_decrease=0.5`; AR
`stationary=False, prop_decrease=0.75`.

**Held-out test, corpus WER (%)**

| | EN clean | EN 20 dB | EN 10 dB | EN 0 dB | AR clean | AR 20 dB | AR 10 dB | AR 0 dB |
|---|---|---|---|---|---|---|---|---|
| No enhancement | 7.2 | 7.0 | 6.8 | 12.3 | 27.1 | 30.2 | 32.6 | 43.5 |
| Spectral gating | 7.4 | 7.2 | 6.6 | 13.6 | 27.6 | 29.4 | 34.4 | 43.5 |
| DeepFilterNet2 | 6.6 | 8.1 | 7.4 | 18.9 | 28.4 | 32.3 | 37.5 | 62.2 |
| Resample-only control | 7.0 | 7.0 | 6.8 | 12.1 | 27.9 | 30.7 | 32.0 | 44.0 |
| **ClearSpeechNet (ours)** | 6.8 | 6.8 | 7.0 | 13.2 | 28.1 | 31.0 | 32.6 | 45.1 |
| **ClearSpeechNet-ASR (ours, v2)** | 6.4 | 6.6 | 7.0 | 12.8 | 27.6 | 30.5 | 34.4 | 44.5 |

**Proposal target** (≥ 10% relative WER reduction, mean of 10 dB and 0 dB, test set). **Not met** by
either method in either language:

| Method | English | Arabic |
|---|---|---|
| Spectral gating | −3.6% | −2.8% |
| DeepFilterNet2 | −31.4% | −29.2% |
| ClearSpeechNet (ours) | −5.0% | −1.8% |
| ClearSpeechNet-ASR (ours, v2) | −3.3% | −4.0% |

What the pilot shows (with 20 utterances, so CIs are wide):

* **DeepFilterNet2 hurts at 0 dB in both languages.** Relative WER change is −53% for English
  (95% CI −93% to −27%) and −43% for Arabic (CI −86% to −14%).
  * In English the extra errors are mostly substitutions.
  * In Arabic, insertions rise from 6 to 42. One utterance falls into a Whisper repetition loop
    ("hallucination") after enhancement.
  * The damage is largest for the technical/other noise category.
* **Spectral gating is within noise of the unenhanced baseline** at every SNR.
* **The resampling-only control** stays within ±3% relative of the baseline. Resampling alone does not
  explain DeepFilterNet2's degradation.
* **Speed.** Enhancement adds an RTF of about 0.014 for DeepFilterNet2 on GPU and about 0.007 for
  spectral gating. In this run, DeepFilterNet2's clean-condition time includes a one-off CUDA warm-up;
  a warm-up pass has since been added to the enhancer.
* **Arabic baseline WER is high** even on clean audio: 27.1% WER but 8.6% CER, against English's 7.2% WER
  and 3.6% CER. Many Arabic word errors are near-misses within a word (hamza and taa-marbuta forms, clitics),
  because spelling forms are not merged by default. Whisper Small is also weaker on Arabic.

**ClearSpeechNet (our model).**
* Training: 2.25 h of training audio (506 English utterances from 17 speakers, 142 Arabic FLEURS clips),
  162 noise files, 40 epochs, about 15 min on the RTX 3050 Ti.
* Validation SI-SDR (held-out training speakers and noise) improves from 10.5 to 15.7 dB (+5.1 dB). The
  model clearly removes noise as a signal-quality measure.
* For ASR, the dev-tuned mask floor came out high (EN 0.6, AR 0.5). Whisper does best when suppression is
  limited to about 5 dB. Stronger suppression raised dev WER in both languages (e.g. EN 14.2% at floor 0
  vs 8.5% at 0.6).
* On the held-out test set it stays close to the unenhanced baseline:
  * Change vs. no enhancement at 0 dB: English −6.9% (CI −40% to +18%), Arabic −3.6% (CI −12% to +3%).
  * It is far less harmful than DeepFilterNet2: at 0 dB, 13.2% vs 18.9% WER in English and 45.1% vs 62.2%
    in Arabic.
  * It does not trigger the insertion/hallucination failures (Arabic 0 dB insertions: 7 vs 42).
  * It is the cheapest neural enhancer here (RTF ≈ 0.005 vs 0.014).
* It does not beat feeding the noisy audio straight to Whisper, and it does not meet the 10% target.
* Training-data limits: the training data is small and unbalanced (1.84 h EN, 0.40 h AR). The Arabic
  download was cut short by a slow connection, and the LibriSpeech download stopped after 19 of the
  planned 30 speakers.

**ClearSpeechNet-ASR (v2): ASR-aware fine-tuning.**
* Method: v1 is fine-tuned with an extra loss that makes the frozen Whisper Small encoder's hidden states
  (layers 4, 8 and 12) for enhanced speech match those for clean speech (`src/asr_loss.py`). Whisper itself
  is not trained.
* First attempt: at lr 3e-4 the pretrained model was destabilised (log kept in
  `archive/clearspeech_net_v2/train_lr3e-4.log`).
* Successful run: at lr 5e-5, 15 epochs (about 15 min), the Whisper-feature distance on validation dropped
  from 0.459 (v1) to 0.416 (unenhanced noisy audio: 0.584), at a small SI-SDR cost (+4.95 → +4.39 dB).
* Dev-tuned mask floors: EN 0.4, AR 0.6. The Arabic value is at the grid edge, and the Arabic dev curve is
  noisy (20 utterances).
* On test, v2 is slightly better than v1 in most conditions:
  * English clean 6.4% (vs 7.2% unenhanced; paired CI of the relative change 0% to +29%).
  * English 0 dB 12.8% (v1 13.2%).
  * Arabic 0 dB 44.5% (v1 45.1%).
  * Arabic 10 dB is worse: 34.4% vs 32.6%.
* It still does not beat feeding the noisy audio straight to Whisper at 10 and 0 dB, and the 10% target is
  not met.
* Training notebook: `notebooks/train_clearspeech_net.ipynb` (kernel "ClearSpeech (.venv)").

These are pilot numbers, not final results. Negative results are kept on purpose.

## Tests

```bash
python -m pytest -m "not model"   # fast unit tests (no model downloads)
python -m pytest                  # everything, including Whisper / DeepFilterNet2 on real pilot data
```

## Limitations

* **Pilot scale.** Each language and part has 20 utterances (about 3–4 min of audio), so confidence
  intervals are wide. The proposal's roughly 1 h per part needs larger subsets, which only means changing
  the config.
* **Arabic dataset.** Arabic uses FLEURS (MSA read speech with an Egyptian-accent subset), not the
  specified Common Voice Arabic 27.0.
* **Arabic speaker audit.** FLEURS has no speaker IDs, so dev/test speaker separation for Arabic cannot be
  verified. Only utterance and sentence overlap are audited.
* **Interfering speech.** The noise mirror has no MUSAN speech, so the interfering-speech condition is not
  run yet.
* **Synthetic mixing.** Additive noise mixing does not model reverberation, Lombard speech or real channel
  effects.
* **SNR definition.** SNR is measured over the whole utterance, including pauses, not over active speech only.
* **Spectral gating grid.** The tuning grid is small (`stationary` × `prop_decrease` ∈ {0.5, 0.75, 1.0}).
  For English, the selected `prop_decrease=0.5` is the grid's lower edge, so milder settings may do better
  on dev.
* **Not reproduced.** The proposal mentions a mentor or real-user evaluation; it is out of scope for the code.
  The original bilingual proposal PDF was not available, so the implementation follows the written task
  description and the original proposal.
