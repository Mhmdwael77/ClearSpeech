# ClearSpeech results - run `2026-12-04_v2`

English and Arabic are reported separately (no pooled word counts). WER/CER are corpus-level (aggregated edit counts). CIs: 95% bootstrap over utterances; comparisons use a paired bootstrap with 1000 resamples. Relative WER reduction > 0 means the method helps; < 0 means it hurts.

## Arabic - dev (fleurs, 200 utterances)

![WER vs SNR](figures/wer_vs_snr_ar_dev.png)

### Main table

| Method | Clean | 20 dB | 10 dB | 0 dB |
|---|---|---|---|---|
| No enhancement | 27.3 / 7.6 | 28.6 / 8.3 | 32.8 / 9.9 | 50.1 / 20.6 |
| Spectral gating | 29.6 / 9.6<br>-8.8% [-25, +0] | 29.2 / 8.4<br>-2.2% [-5, +0] | 33.0 / 10.0<br>-0.7% [-3, +1] | 50.4 / 20.7<br>-0.6% [-6, +5] |
| DeepFilterNet2 | 28.6 / 8.4<br>-4.8% [-8, -2] \* | 31.5 / 9.7<br>-10.3% [-15, -6] \*\* | 37.4 / 12.4<br>-14.0% [-19, -10] \*\* | 70.5 / 38.6<br>-40.8% [-57, -25] \*\* |
| Resample-only control | 27.4 / 7.7<br>-0.7% [-2, +0] | 28.7 / 8.2<br>-0.5% [-2, +1] | 32.8 / 10.0<br>-0.1% [-2, +2] | 52.1 / 23.2<br>-4.2% [-11, +0] |
| ClearSpeechNet (ours) | 27.3 / 7.5<br>+0.0% [-1, +1] | 28.2 / 8.2<br>+1.2% [-0, +3] | 32.7 / 9.8<br>+0.3% [-1, +2] | 48.8 / 19.4<br>+2.6% [-0, +7] |
| ClearSpeechNet-ASR (ours, v2) | 27.6 / 7.7<br>-1.3% [-3, +0] | 28.4 / 8.2<br>+0.4% [-1, +2] | 32.7 / 9.8<br>+0.2% [-1, +2] | 49.1 / 19.4<br>+2.0% [-1, +7] |
| ClearSpeechNet v3 (ours, 50 h) | 27.5 / 7.7<br>-0.9% [-3, +1] | 28.4 / 8.1<br>+0.6% [-1, +2] | 32.8 / 9.9<br>-0.2% [-2, +1] | 49.9 / 20.7<br>+0.2% [-1, +1] |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 27.6 / 7.8<br>-1.2% [-3, +0] | 28.3 / 8.2<br>+0.9% [-0, +2] | 32.7 / 9.9<br>+0.2% [-1, +1] | 50.0 / 20.7<br>+0.1% [-1, +1] |

Cells: WER / CER (%); for enhancers, relative WER change vs. no enhancement (+ = fewer errors) with its paired-bootstrap 95% CI. \* = CI excludes 0; \*\* = also significant after Holm correction over all comparisons of this language and split.

### Corpus WER / CER

| condition | method | n_utterances | wer | wer_ci_low | wer_ci_high | cer | substitutions | deletions | insertions | reference_words | enhancement_rtf | total_rtf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | ClearSpeechNet (ours) | 200 | 27.25% | 25.15% | 29.28% | 7.55% | 924 | 46 | 35 | 3688 | 0.005 | 0.170 |
| clean | ClearSpeechNet-ASR (ours, v2) | 200 | 27.60% | 25.54% | 29.72% | 7.70% | 935 | 48 | 35 | 3688 | 0.004 | 0.170 |
| clean | ClearSpeechNet v3 (ours, 50 h) | 200 | 27.49% | 25.43% | 29.61% | 7.68% | 929 | 48 | 37 | 3688 | 0.005 | 0.173 |
| clean | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 200 | 27.58% | 25.55% | 29.66% | 7.77% | 936 | 49 | 32 | 3688 | 0.005 | 0.173 |
| clean | DeepFilterNet2 | 200 | 28.55% | 26.11% | 30.81% | 8.40% | 959 | 58 | 36 | 3688 | 0.098 | 0.261 |
| clean | No enhancement | 200 | 27.25% | 25.16% | 29.28% | 7.64% | 924 | 48 | 33 | 3688 | 0.000 | 0.165 |
| clean | Resample-only control | 200 | 27.44% | 25.39% | 29.46% | 7.70% | 931 | 47 | 34 | 3688 | 0.000 | 0.166 |
| clean | Spectral gating | 200 | 29.64% | 25.72% | 35.35% | 9.63% | 933 | 49 | 111 | 3688 | 0.006 | 0.179 |
| snr20 | ClearSpeechNet (ours) | 200 | 28.20% | 25.99% | 30.31% | 8.17% | 949 | 50 | 41 | 3688 | 0.004 | 0.170 |
| snr20 | ClearSpeechNet-ASR (ours, v2) | 200 | 28.44% | 26.26% | 30.58% | 8.21% | 958 | 51 | 40 | 3688 | 0.004 | 0.170 |
| snr20 | ClearSpeechNet v3 (ours, 50 h) | 200 | 28.39% | 26.12% | 30.56% | 8.12% | 956 | 50 | 41 | 3688 | 0.005 | 0.174 |
| snr20 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 200 | 28.31% | 25.97% | 30.56% | 8.17% | 954 | 50 | 40 | 3688 | 0.005 | 0.174 |
| snr20 | DeepFilterNet2 | 200 | 31.48% | 28.99% | 33.86% | 9.71% | 1030 | 84 | 47 | 3688 | 0.012 | 0.177 |
| snr20 | No enhancement | 200 | 28.55% | 26.19% | 30.69% | 8.27% | 963 | 51 | 39 | 3688 | 0.000 | 0.165 |
| snr20 | Resample-only control | 200 | 28.69% | 26.31% | 30.84% | 8.18% | 965 | 55 | 38 | 3688 | 0.000 | 0.166 |
| snr20 | Spectral gating | 200 | 29.18% | 26.72% | 31.38% | 8.37% | 980 | 52 | 44 | 3688 | 0.006 | 0.177 |
| snr10 | ClearSpeechNet (ours) | 200 | 32.67% | 30.27% | 34.97% | 9.76% | 1092 | 60 | 53 | 3688 | 0.004 | 0.172 |
| snr10 | ClearSpeechNet-ASR (ours, v2) | 200 | 32.73% | 30.35% | 35.02% | 9.77% | 1095 | 58 | 54 | 3688 | 0.004 | 0.172 |
| snr10 | ClearSpeechNet v3 (ours, 50 h) | 200 | 32.84% | 30.56% | 35.15% | 9.90% | 1094 | 60 | 57 | 3688 | 0.005 | 0.175 |
| snr10 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 200 | 32.70% | 30.45% | 34.93% | 9.86% | 1090 | 60 | 56 | 3688 | 0.005 | 0.175 |
| snr10 | DeepFilterNet2 | 200 | 37.36% | 34.81% | 39.90% | 12.42% | 1230 | 100 | 48 | 3688 | 0.012 | 0.178 |
| snr10 | No enhancement | 200 | 32.78% | 30.48% | 35.09% | 9.89% | 1095 | 60 | 54 | 3688 | 0.000 | 0.166 |
| snr10 | Resample-only control | 200 | 32.81% | 30.44% | 35.10% | 9.97% | 1091 | 61 | 58 | 3688 | 0.000 | 0.167 |
| snr10 | Spectral gating | 200 | 33.03% | 30.74% | 35.30% | 10.03% | 1093 | 69 | 56 | 3688 | 0.006 | 0.178 |
| snr0 | ClearSpeechNet (ours) | 200 | 48.75% | 45.59% | 51.86% | 19.39% | 1623 | 95 | 80 | 3688 | 0.004 | 0.176 |
| snr0 | ClearSpeechNet-ASR (ours, v2) | 200 | 49.05% | 45.89% | 52.34% | 19.41% | 1623 | 104 | 82 | 3688 | 0.004 | 0.176 |
| snr0 | ClearSpeechNet v3 (ours, 50 h) | 200 | 49.95% | 46.48% | 53.87% | 20.73% | 1628 | 99 | 115 | 3688 | 0.005 | 0.181 |
| snr0 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 200 | 50.00% | 46.48% | 53.98% | 20.70% | 1618 | 106 | 120 | 3688 | 0.005 | 0.181 |
| snr0 | DeepFilterNet2 | 200 | 70.47% | 62.29% | 80.03% | 38.58% | 1844 | 300 | 455 | 3688 | 0.012 | 0.201 |
| snr0 | No enhancement | 200 | 50.05% | 46.51% | 54.08% | 20.59% | 1628 | 96 | 122 | 3688 | 0.000 | 0.173 |
| snr0 | Resample-only control | 200 | 52.14% | 48.02% | 57.48% | 23.23% | 1639 | 102 | 182 | 3688 | 0.000 | 0.178 |
| snr0 | Spectral gating | 200 | 50.35% | 46.55% | 54.44% | 20.65% | 1634 | 89 | 134 | 3688 | 0.006 | 0.185 |

### Enhancement vs. un-enhanced input (paired bootstrap)

| condition | method | baseline_wer | system_wer | relative_wer_reduction | relative_wer_reduction_ci_low | relative_wer_reduction_ci_high | p_system_not_better |
|---|---|---|---|---|---|---|---|
| clean | ClearSpeechNet (ours) | 27.25% | 27.25% | 0.00% | -1.48% | 1.32% | 0.506 |
| clean | ClearSpeechNet-ASR (ours, v2) | 27.25% | 27.60% | -1.29% | -2.83% | 0.10% | 0.972 |
| clean | ClearSpeechNet v3 (ours, 50 h) | 27.25% | 27.49% | -0.90% | -2.53% | 0.56% | 0.887 |
| clean | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 27.25% | 27.58% | -1.19% | -2.65% | 0.29% | 0.958 |
| clean | DeepFilterNet2 | 27.25% | 28.55% | -4.78% | -8.45% | -1.63% | 0.998 |
| clean | Resample-only control | 27.25% | 27.44% | -0.70% | -1.85% | 0.41% | 0.891 |
| clean | Spectral gating | 27.25% | 29.64% | -8.76% | -24.78% | 0.11% | 0.970 |
| snr20 | ClearSpeechNet (ours) | 28.55% | 28.20% | 1.23% | -0.42% | 2.94% | 0.090 |
| snr20 | ClearSpeechNet-ASR (ours, v2) | 28.55% | 28.44% | 0.38% | -1.34% | 1.83% | 0.355 |
| snr20 | ClearSpeechNet v3 (ours, 50 h) | 28.55% | 28.39% | 0.57% | -0.72% | 1.84% | 0.234 |
| snr20 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 28.55% | 28.31% | 0.85% | -0.40% | 2.17% | 0.113 |
| snr20 | DeepFilterNet2 | 28.55% | 31.48% | -10.26% | -14.79% | -6.16% | 1.000 |
| snr20 | Resample-only control | 28.55% | 28.69% | -0.47% | -2.12% | 0.89% | 0.773 |
| snr20 | Spectral gating | 28.55% | 29.18% | -2.18% | -4.53% | 0.19% | 0.972 |
| snr10 | ClearSpeechNet (ours) | 32.78% | 32.67% | 0.33% | -1.26% | 1.96% | 0.351 |
| snr10 | ClearSpeechNet-ASR (ours, v2) | 32.78% | 32.73% | 0.17% | -1.35% | 1.70% | 0.421 |
| snr10 | ClearSpeechNet v3 (ours, 50 h) | 32.78% | 32.84% | -0.17% | -1.62% | 1.30% | 0.605 |
| snr10 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 32.78% | 32.70% | 0.25% | -0.84% | 1.33% | 0.360 |
| snr10 | DeepFilterNet2 | 32.78% | 37.36% | -13.98% | -18.83% | -9.60% | 1.000 |
| snr10 | Resample-only control | 32.78% | 32.81% | -0.08% | -1.70% | 1.58% | 0.577 |
| snr10 | Spectral gating | 32.78% | 33.03% | -0.74% | -2.81% | 1.19% | 0.782 |
| snr0 | ClearSpeechNet (ours) | 50.05% | 48.75% | 2.60% | -0.35% | 7.35% | 0.073 |
| snr0 | ClearSpeechNet-ASR (ours, v2) | 50.05% | 49.05% | 2.00% | -0.91% | 6.90% | 0.216 |
| snr0 | ClearSpeechNet v3 (ours, 50 h) | 50.05% | 49.95% | 0.22% | -1.05% | 1.36% | 0.380 |
| snr0 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 50.05% | 50.00% | 0.11% | -0.73% | 0.99% | 0.443 |
| snr0 | DeepFilterNet2 | 50.05% | 70.47% | -40.79% | -56.94% | -25.34% | 1.000 |
| snr0 | Resample-only control | 50.05% | 52.14% | -4.17% | -10.55% | 0.00% | 0.978 |
| snr0 | Spectral gating | 50.05% | 50.35% | -0.60% | -6.38% | 4.54% | 0.581 |

### Insertions and hallucinations

| Method | Clean | 20 dB | 10 dB | 0 dB |
|---|---|---|---|---|
| No enhancement | 0.89% (33; H=0) | 1.06% (39; H=0) | 1.46% (54; H=0) | 3.31% (122; H=1) |
| Spectral gating | 3.01% (111; H=1)<br>+2.11 pp [-0.05, +6.39]; new H=1 | 1.19% (44; H=0)<br>+0.14 pp [+0.00, +0.30]; new H=0 | 1.52% (56; H=0)<br>+0.05 pp [-0.14, +0.27]; new H=0 | 3.63% (134; H=2)<br>+0.33 pp [-2.30, +3.26]; new H=1 |
| DeepFilterNet2 | 0.98% (36; H=0)<br>+0.08 pp [-0.14, +0.31]; new H=0 | 1.27% (47; H=0)<br>+0.22 pp [-0.03, +0.53]; new H=0 | 1.30% (48; H=0)<br>-0.16 pp [-0.51, +0.17]; new H=0 | 12.34% (455; H=9)<br>+9.03 pp [+2.49, +16.87] \*; new H=9 |
| Resample-only control | 0.92% (34; H=0)<br>+0.03 pp [-0.06, +0.13]; new H=0 | 1.03% (38; H=0)<br>-0.03 pp [-0.08, +0.00]; new H=0 | 1.57% (58; H=0)<br>+0.11 pp [-0.03, +0.26]; new H=0 | 4.93% (182; H=3)<br>+1.63 pp [-0.22, +4.68]; new H=2 |
| ClearSpeechNet (ours) | 0.95% (35; H=0)<br>+0.05 pp [+0.00, +0.17]; new H=0 | 1.11% (41; H=0)<br>+0.05 pp [-0.08, +0.19]; new H=0 | 1.44% (53; H=0)<br>-0.03 pp [-0.24, +0.14]; new H=0 | 2.17% (80; H=0)<br>-1.14 pp [-2.97, -0.18] \*; new H=0 |
| ClearSpeechNet-ASR (ours, v2) | 0.95% (35; H=0)<br>+0.05 pp [+0.00, +0.17]; new H=0 | 1.08% (40; H=0)<br>+0.03 pp [-0.05, +0.13]; new H=0 | 1.46% (54; H=0)<br>+0.00 pp [-0.21, +0.19]; new H=0 | 2.22% (82; H=0)<br>-1.08 pp [-2.89, -0.13] \*; new H=0 |
| ClearSpeechNet v3 (ours, 50 h) | 1.00% (37; H=0)<br>+0.11 pp [+0.00, +0.25]; new H=0 | 1.11% (41; H=0)<br>+0.05 pp [+0.00, +0.14]; new H=0 | 1.55% (57; H=0)<br>+0.08 pp [-0.13, +0.27]; new H=0 | 3.12% (115; H=1)<br>-0.19 pp [-0.49, +0.08]; new H=0 |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 0.87% (32; H=0)<br>-0.03 pp [-0.11, +0.06]; new H=0 | 1.08% (40; H=0)<br>+0.03 pp [+0.00, +0.08]; new H=0 | 1.52% (56; H=0)<br>+0.05 pp [-0.08, +0.19]; new H=0 | 3.25% (120; H=1)<br>-0.05 pp [-0.29, +0.24]; new H=0 |

Cells: insertion rate = insertions / reference words (total insertions; H = utterances flagged as hallucinated: an n-gram (n <= 4) repeated >= 4 times in a row, or >= 10 insertions and >= 50% of the reference length). For enhancers: change in insertion rate vs. no enhancement in percentage points (+ = more insertions) with paired-bootstrap 95% CI; \* = CI excludes 0; \*\* = Holm-significant; new H = utterances hallucinated with the enhancer but not without it.

### Sensitivity: without hallucinated utterances

Excluded 13 (utterance, condition) pairs flagged as hallucinated under any method (per condition: {'clean': 1, 'snr0': 12}); the same pairs are dropped for every method so the comparison stays paired. IDs in `ar_dev_sensitivity_excluded.csv`. The main table above (all utterances) is primary.

| Method | Clean | 20 dB | 10 dB | 0 dB |
|---|---|---|---|---|
| No enhancement | 27.1 / 7.6 | 28.6 / 8.3 | 32.8 / 9.9 | 47.1 / 17.8 |
| Spectral gating | 27.5 / 7.8<br>-1.2% [-3, +1] | 29.2 / 8.4<br>-2.2% [-5, +0] | 33.0 / 10.0<br>-0.7% [-3, +1] | 47.1 / 17.7<br>+0.0% [-2, +2] |
| DeepFilterNet2 | 28.4 / 8.4<br>-4.7% [-9, -1] \* | 31.5 / 9.7<br>-10.3% [-15, -6] \*\* | 37.4 / 12.4<br>-14.0% [-19, -10] \*\* | 59.0 / 29.5<br>-25.2% [-30, -21] \*\* |
| Resample-only control | 27.3 / 7.6<br>-0.7% [-2, +0] | 28.7 / 8.2<br>-0.5% [-2, +1] | 32.8 / 10.0<br>-0.1% [-2, +2] | 47.3 / 17.9<br>-0.5% [-2, +1] |
| ClearSpeechNet (ours) | 27.1 / 7.5<br>+0.0% [-1, +1] | 28.2 / 8.2<br>+1.2% [-0, +3] | 32.7 / 9.8<br>+0.3% [-1, +2] | 46.9 / 18.1<br>+0.4% [-1, +2] |
| ClearSpeechNet-ASR (ours, v2) | 27.5 / 7.7<br>-1.3% [-3, +0] | 28.4 / 8.2<br>+0.4% [-1, +2] | 32.7 / 9.8<br>+0.2% [-1, +2] | 47.2 / 18.1<br>-0.1% [-1, +1] |
| ClearSpeechNet v3 (ours, 50 h) | 27.4 / 7.6<br>-0.9% [-3, +1] | 28.4 / 8.1<br>+0.6% [-1, +2] | 32.8 / 9.9<br>-0.2% [-2, +1] | 47.1 / 18.0<br>+0.1% [-1, +1] |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 27.5 / 7.7<br>-1.2% [-3, +0] | 28.3 / 8.2<br>+0.9% [-0, +2] | 32.7 / 9.9<br>+0.2% [-1, +1] | 47.1 / 17.9<br>+0.1% [-1, +1] |

Cells: WER / CER (%); for enhancers, relative WER change vs. no enhancement (+ = fewer errors) with its paired-bootstrap 95% CI. \* = CI excludes 0; \*\* = also significant after Holm correction over all comparisons of this language and split.

### Proposal target (>= 10% relative WER reduction, mean of 10 dB and 0 dB)

| method | rel_wer_reduction_snr10 | rel_wer_reduction_snr0 | average | meets_10pct_target |
|---|---|---|---|---|
| ClearSpeechNet (ours) | 0.33% | 2.60% | 1.47% | False |
| ClearSpeechNet-ASR (ours, v2) | 0.17% | 2.00% | 1.08% | False |
| ClearSpeechNet v3 (ours, 50 h) | -0.17% | 0.22% | 0.03% | False |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 0.25% | 0.11% | 0.18% | False |
| DeepFilterNet2 | -13.98% | -40.79% | -27.38% | False |
| Resample-only control | -0.08% | -4.17% | -2.13% | False |
| Spectral gating | -0.74% | -0.60% | -0.67% | False |

_Target is defined on the held-out test set; this is a development-set check._

### By noise category

| condition | noise_category | method | n_utterances | wer | cer |
|---|---|---|---|---|---|
| snr20 | background | ClearSpeechNet (ours) | 100 | 28.59% | 8.40% |
| snr20 | background | ClearSpeechNet-ASR (ours, v2) | 100 | 28.69% | 8.40% |
| snr20 | background | ClearSpeechNet v3 (ours, 50 h) | 100 | 28.85% | 8.36% |
| snr20 | background | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 28.59% | 8.35% |
| snr20 | background | DeepFilterNet2 | 100 | 30.72% | 9.88% |
| snr20 | background | No enhancement | 100 | 28.96% | 8.50% |
| snr20 | background | Resample-only control | 100 | 29.17% | 8.39% |
| snr20 | background | Spectral gating | 100 | 28.91% | 8.44% |
| snr20 | other_noise | ClearSpeechNet (ours) | 100 | 27.80% | 7.93% |
| snr20 | other_noise | ClearSpeechNet-ASR (ours, v2) | 100 | 28.19% | 8.01% |
| snr20 | other_noise | ClearSpeechNet v3 (ours, 50 h) | 100 | 27.91% | 7.87% |
| snr20 | other_noise | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 28.02% | 7.98% |
| snr20 | other_noise | DeepFilterNet2 | 100 | 32.27% | 9.53% |
| snr20 | other_noise | No enhancement | 100 | 28.13% | 8.03% |
| snr20 | other_noise | Resample-only control | 100 | 28.19% | 7.95% |
| snr20 | other_noise | Spectral gating | 100 | 29.45% | 8.30% |
| snr10 | background | ClearSpeechNet (ours) | 100 | 32.59% | 9.88% |
| snr10 | background | ClearSpeechNet-ASR (ours, v2) | 100 | 32.32% | 9.81% |
| snr10 | background | ClearSpeechNet v3 (ours, 50 h) | 100 | 32.69% | 10.03% |
| snr10 | background | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 32.69% | 10.02% |
| snr10 | background | DeepFilterNet2 | 100 | 36.59% | 12.26% |
| snr10 | background | No enhancement | 100 | 32.75% | 10.02% |
| snr10 | background | Resample-only control | 100 | 32.59% | 10.12% |
| snr10 | background | Spectral gating | 100 | 33.23% | 10.28% |
| snr10 | other_noise | ClearSpeechNet (ours) | 100 | 32.76% | 9.63% |
| snr10 | other_noise | ClearSpeechNet-ASR (ours, v2) | 100 | 33.15% | 9.74% |
| snr10 | other_noise | ClearSpeechNet v3 (ours, 50 h) | 100 | 32.98% | 9.77% |
| snr10 | other_noise | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 32.71% | 9.70% |
| snr10 | other_noise | DeepFilterNet2 | 100 | 38.17% | 12.58% |
| snr10 | other_noise | No enhancement | 100 | 32.82% | 9.75% |
| snr10 | other_noise | Resample-only control | 100 | 33.04% | 9.81% |
| snr10 | other_noise | Spectral gating | 100 | 32.82% | 9.76% |
| snr0 | background | ClearSpeechNet (ours) | 100 | 47.73% | 18.70% |
| snr0 | background | ClearSpeechNet-ASR (ours, v2) | 100 | 48.00% | 18.73% |
| snr0 | background | ClearSpeechNet v3 (ours, 50 h) | 100 | 47.95% | 18.50% |
| snr0 | background | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 48.11% | 18.71% |
| snr0 | background | DeepFilterNet2 | 100 | 68.27% | 35.94% |
| snr0 | background | No enhancement | 100 | 48.32% | 18.68% |
| snr0 | background | Resample-only control | 100 | 49.33% | 20.35% |
| snr0 | background | Spectral gating | 100 | 47.73% | 18.08% |
| snr0 | other_noise | ClearSpeechNet (ours) | 100 | 49.81% | 20.10% |
| snr0 | other_noise | ClearSpeechNet-ASR (ours, v2) | 100 | 50.14% | 20.11% |
| snr0 | other_noise | ClearSpeechNet v3 (ours, 50 h) | 100 | 52.01% | 23.01% |
| snr0 | other_noise | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 51.96% | 22.74% |
| snr0 | other_noise | DeepFilterNet2 | 100 | 72.75% | 41.28% |
| snr0 | other_noise | No enhancement | 100 | 51.85% | 22.55% |
| snr0 | other_noise | Resample-only control | 100 | 55.05% | 26.17% |
| snr0 | other_noise | Spectral gating | 100 | 53.06% | 23.29% |

## Arabic - test (fleurs, 200 utterances)

![WER vs SNR](figures/wer_vs_snr_ar_test.png)

### Main table

| Method | Clean | 20 dB | 10 dB | 0 dB |
|---|---|---|---|---|
| No enhancement | 27.1 / 9.2 | 28.0 / 8.5 | 31.8 / 11.0 | 45.3 / 19.6 |
| Spectral gating | 26.5 / 8.0<br>+2.0% [-1, +5] | 29.0 / 9.6<br>-3.4% [-12, +2] | 31.7 / 10.1<br>+0.3% [-2, +3] | 44.6 / 19.8<br>+1.6% [-2, +5] |
| DeepFilterNet2 | 27.1 / 9.2<br>-0.1% [-3, +3] | 29.0 / 9.2<br>-3.6% [-9, +1] | 34.6 / 11.7<br>-8.7% [-13, -4] \*\* | 67.5 / 36.8<br>-48.8% [-70, -29] \*\* |
| Resample-only control | 26.5 / 8.9<br>+2.3% [+0, +5] \* | 27.9 / 8.5<br>+0.3% [-1, +2] | 31.4 / 10.9<br>+1.3% [-1, +3] | 44.9 / 20.5<br>+1.0% [-1, +3] |
| ClearSpeechNet (ours) | 26.6 / 8.0<br>+1.8% [-1, +5] | 28.2 / 8.5<br>-0.6% [-2, +1] | 32.2 / 11.4<br>-1.2% [-4, +1] | 45.6 / 21.2<br>-0.6% [-5, +3] |
| ClearSpeechNet-ASR (ours, v2) | 26.3 / 8.0<br>+2.9% [+0, +6] \* | 28.2 / 8.6<br>-0.8% [-3, +1] | 32.4 / 11.4<br>-1.8% [-4, -0] \* | 45.3 / 21.1<br>+0.1% [-4, +4] |
| ClearSpeechNet v3 (ours, 50 h) | 26.1 / 7.8<br>+3.7% [+1, +7] \* | 28.8 / 9.6<br>-2.7% [-11, +3] | 31.4 / 10.3<br>+1.3% [-0, +3] | 44.3 / 19.6<br>+2.4% [-0, +6] |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 26.7 / 9.1<br>+1.3% [-0, +3] | 29.1 / 9.6<br>-3.8% [-13, +1] | 31.8 / 11.3<br>+0.0% [-2, +1] | 44.9 / 20.9<br>+0.9% [-3, +5] |

Cells: WER / CER (%); for enhancers, relative WER change vs. no enhancement (+ = fewer errors) with its paired-bootstrap 95% CI. \* = CI excludes 0; \*\* = also significant after Holm correction over all comparisons of this language and split.

### Corpus WER / CER

| condition | method | n_utterances | wer | wer_ci_low | wer_ci_high | cer | substitutions | deletions | insertions | reference_words | enhancement_rtf | total_rtf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | ClearSpeechNet (ours) | 200 | 26.58% | 24.35% | 28.89% | 7.98% | 900 | 44 | 50 | 3739 | 0.005 | 0.174 |
| clean | ClearSpeechNet-ASR (ours, v2) | 200 | 26.29% | 24.00% | 28.60% | 7.96% | 892 | 43 | 48 | 3739 | 0.005 | 0.173 |
| clean | ClearSpeechNet v3 (ours, 50 h) | 200 | 26.08% | 23.89% | 28.40% | 7.83% | 883 | 43 | 49 | 3739 | 0.005 | 0.176 |
| clean | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 200 | 26.72% | 24.39% | 29.06% | 9.06% | 894 | 56 | 49 | 3739 | 0.005 | 0.178 |
| clean | DeepFilterNet2 | 200 | 27.09% | 24.62% | 29.47% | 9.18% | 911 | 56 | 46 | 3739 | 0.097 | 0.265 |
| clean | No enhancement | 200 | 27.07% | 24.60% | 29.45% | 9.15% | 907 | 56 | 49 | 3739 | 0.000 | 0.172 |
| clean | Resample-only control | 200 | 26.45% | 24.10% | 28.75% | 8.95% | 887 | 55 | 47 | 3739 | 0.000 | 0.170 |
| clean | Spectral gating | 200 | 26.53% | 24.17% | 28.85% | 7.98% | 900 | 42 | 50 | 3739 | 0.006 | 0.178 |
| snr20 | ClearSpeechNet (ours) | 200 | 28.19% | 25.91% | 30.40% | 8.55% | 944 | 49 | 61 | 3739 | 0.005 | 0.174 |
| snr20 | ClearSpeechNet-ASR (ours, v2) | 200 | 28.24% | 25.98% | 30.48% | 8.59% | 944 | 50 | 62 | 3739 | 0.005 | 0.173 |
| snr20 | ClearSpeechNet v3 (ours, 50 h) | 200 | 28.78% | 25.88% | 32.62% | 9.55% | 931 | 48 | 97 | 3739 | 0.005 | 0.179 |
| snr20 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 200 | 29.10% | 26.08% | 32.97% | 9.63% | 941 | 48 | 99 | 3739 | 0.005 | 0.179 |
| snr20 | DeepFilterNet2 | 200 | 29.05% | 26.64% | 31.58% | 9.23% | 969 | 56 | 61 | 3739 | 0.013 | 0.180 |
| snr20 | No enhancement | 200 | 28.03% | 25.77% | 30.26% | 8.53% | 942 | 47 | 59 | 3739 | 0.000 | 0.170 |
| snr20 | Resample-only control | 200 | 27.95% | 25.62% | 30.23% | 8.55% | 936 | 48 | 61 | 3739 | 0.000 | 0.169 |
| snr20 | Spectral gating | 200 | 28.99% | 25.96% | 32.78% | 9.63% | 941 | 46 | 97 | 3739 | 0.006 | 0.181 |
| snr10 | ClearSpeechNet (ours) | 200 | 32.20% | 29.51% | 35.22% | 11.45% | 1062 | 75 | 67 | 3739 | 0.005 | 0.179 |
| snr10 | ClearSpeechNet-ASR (ours, v2) | 200 | 32.39% | 29.84% | 35.20% | 11.42% | 1069 | 76 | 66 | 3739 | 0.005 | 0.178 |
| snr10 | ClearSpeechNet v3 (ours, 50 h) | 200 | 31.40% | 28.93% | 34.05% | 10.25% | 1047 | 63 | 64 | 3739 | 0.005 | 0.180 |
| snr10 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 200 | 31.83% | 29.41% | 34.49% | 11.25% | 1053 | 75 | 62 | 3739 | 0.005 | 0.183 |
| snr10 | DeepFilterNet2 | 200 | 34.58% | 32.06% | 37.30% | 11.74% | 1148 | 72 | 73 | 3739 | 0.013 | 0.180 |
| snr10 | No enhancement | 200 | 31.83% | 29.35% | 34.48% | 10.99% | 1056 | 66 | 68 | 3739 | 0.000 | 0.174 |
| snr10 | Resample-only control | 200 | 31.43% | 28.96% | 34.14% | 10.89% | 1039 | 70 | 66 | 3739 | 0.000 | 0.172 |
| snr10 | Spectral gating | 200 | 31.75% | 29.15% | 34.59% | 10.11% | 1071 | 49 | 67 | 3739 | 0.006 | 0.179 |
| snr0 | ClearSpeechNet (ours) | 200 | 45.60% | 41.94% | 49.71% | 21.19% | 1496 | 87 | 122 | 3739 | 0.005 | 0.189 |
| snr0 | ClearSpeechNet-ASR (ours, v2) | 200 | 45.31% | 41.55% | 49.43% | 21.11% | 1486 | 88 | 120 | 3739 | 0.005 | 0.187 |
| snr0 | ClearSpeechNet v3 (ours, 50 h) | 200 | 44.26% | 40.76% | 47.75% | 19.55% | 1468 | 81 | 106 | 3739 | 0.005 | 0.189 |
| snr0 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 200 | 44.93% | 41.20% | 49.09% | 20.92% | 1480 | 87 | 113 | 3739 | 0.005 | 0.190 |
| snr0 | DeepFilterNet2 | 200 | 67.48% | 56.48% | 79.03% | 36.82% | 1658 | 163 | 702 | 3739 | 0.013 | 0.211 |
| snr0 | No enhancement | 200 | 45.33% | 41.54% | 49.27% | 19.61% | 1480 | 90 | 125 | 3739 | 0.000 | 0.183 |
| snr0 | Resample-only control | 200 | 44.88% | 41.20% | 48.68% | 20.52% | 1466 | 88 | 124 | 3739 | 0.000 | 0.182 |
| snr0 | Spectral gating | 200 | 44.61% | 41.26% | 48.15% | 19.81% | 1473 | 94 | 101 | 3739 | 0.006 | 0.190 |

### Enhancement vs. un-enhanced input (paired bootstrap)

| condition | method | baseline_wer | system_wer | relative_wer_reduction | relative_wer_reduction_ci_low | relative_wer_reduction_ci_high | p_system_not_better |
|---|---|---|---|---|---|---|---|
| clean | ClearSpeechNet (ours) | 27.07% | 26.58% | 1.78% | -0.53% | 5.08% | 0.100 |
| clean | ClearSpeechNet-ASR (ours, v2) | 27.07% | 26.29% | 2.87% | 0.10% | 6.41% | 0.023 |
| clean | ClearSpeechNet v3 (ours, 50 h) | 27.07% | 26.08% | 3.66% | 0.77% | 7.13% | 0.004 |
| clean | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 27.07% | 26.72% | 1.28% | -0.20% | 2.81% | 0.052 |
| clean | DeepFilterNet2 | 27.07% | 27.09% | -0.10% | -3.42% | 2.95% | 0.545 |
| clean | Resample-only control | 27.07% | 26.45% | 2.27% | 0.21% | 4.74% | 0.020 |
| clean | Spectral gating | 27.07% | 26.53% | 1.98% | -0.83% | 5.14% | 0.090 |
| snr20 | ClearSpeechNet (ours) | 28.03% | 28.19% | -0.57% | -2.46% | 1.25% | 0.736 |
| snr20 | ClearSpeechNet-ASR (ours, v2) | 28.03% | 28.24% | -0.76% | -2.80% | 1.26% | 0.780 |
| snr20 | ClearSpeechNet v3 (ours, 50 h) | 28.03% | 28.78% | -2.67% | -11.42% | 2.67% | 0.681 |
| snr20 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 28.03% | 29.10% | -3.82% | -12.51% | 0.92% | 0.847 |
| snr20 | DeepFilterNet2 | 28.03% | 29.05% | -3.63% | -8.83% | 0.65% | 0.951 |
| snr20 | Resample-only control | 28.03% | 27.95% | 0.29% | -1.23% | 1.77% | 0.389 |
| snr20 | Spectral gating | 28.03% | 28.99% | -3.44% | -11.63% | 1.66% | 0.814 |
| snr10 | ClearSpeechNet (ours) | 31.83% | 32.20% | -1.18% | -4.10% | 1.17% | 0.822 |
| snr10 | ClearSpeechNet-ASR (ours, v2) | 31.83% | 32.39% | -1.76% | -3.52% | -0.08% | 0.984 |
| snr10 | ClearSpeechNet v3 (ours, 50 h) | 31.83% | 31.40% | 1.34% | -0.49% | 3.18% | 0.093 |
| snr10 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 31.83% | 31.83% | 0.00% | -1.74% | 1.45% | 0.506 |
| snr10 | DeepFilterNet2 | 31.83% | 34.58% | -8.66% | -13.30% | -4.31% | 1.000 |
| snr10 | Resample-only control | 31.83% | 31.43% | 1.26% | -0.58% | 2.99% | 0.091 |
| snr10 | Spectral gating | 31.83% | 31.75% | 0.25% | -2.14% | 2.90% | 0.439 |
| snr0 | ClearSpeechNet (ours) | 45.33% | 45.60% | -0.59% | -4.93% | 3.33% | 0.630 |
| snr0 | ClearSpeechNet-ASR (ours, v2) | 45.33% | 45.31% | 0.06% | -4.42% | 4.00% | 0.505 |
| snr0 | ClearSpeechNet v3 (ours, 50 h) | 45.33% | 44.26% | 2.36% | -0.18% | 5.71% | 0.044 |
| snr0 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 45.33% | 44.93% | 0.88% | -3.23% | 4.72% | 0.344 |
| snr0 | DeepFilterNet2 | 45.33% | 67.48% | -48.85% | -69.69% | -29.38% | 1.000 |
| snr0 | Resample-only control | 45.33% | 44.88% | 1.00% | -0.53% | 2.54% | 0.108 |
| snr0 | Spectral gating | 45.33% | 44.61% | 1.59% | -1.62% | 5.11% | 0.218 |

### Insertions and hallucinations

| Method | Clean | 20 dB | 10 dB | 0 dB |
|---|---|---|---|---|
| No enhancement | 1.31% (49; H=0) | 1.58% (59; H=0) | 1.82% (68; H=0) | 3.34% (125; H=2) |
| Spectral gating | 1.34% (50; H=0)<br>+0.03 pp [-0.08, +0.14]; new H=0 | 2.59% (97; H=1)<br>+1.02 pp [-0.08, +3.23]; new H=1 | 1.79% (67; H=0)<br>-0.03 pp [-0.32, +0.31]; new H=0 | 2.70% (101; H=0)<br>-0.64 pp [-2.26, +0.38]; new H=0 |
| DeepFilterNet2 | 1.23% (46; H=0)<br>-0.08 pp [-0.34, +0.18]; new H=0 | 1.63% (61; H=1)<br>+0.05 pp [-0.38, +0.61]; new H=1 | 1.95% (73; H=0)<br>+0.13 pp [-0.21, +0.48]; new H=0 | 18.78% (702; H=12)<br>+15.43 pp [+7.04, +24.87] \*\*; new H=11 |
| Resample-only control | 1.26% (47; H=0)<br>-0.05 pp [-0.20, +0.05]; new H=0 | 1.63% (61; H=0)<br>+0.05 pp [-0.11, +0.22]; new H=0 | 1.77% (66; H=0)<br>-0.05 pp [-0.17, +0.06]; new H=0 | 3.32% (124; H=1)<br>-0.03 pp [-0.40, +0.35]; new H=0 |
| ClearSpeechNet (ours) | 1.34% (50; H=0)<br>+0.03 pp [-0.08, +0.14]; new H=0 | 1.63% (61; H=0)<br>+0.05 pp [-0.11, +0.21]; new H=0 | 1.79% (67; H=1)<br>-0.03 pp [-0.21, +0.17]; new H=1 | 3.26% (122; H=2)<br>-0.08 pp [-1.62, +1.45]; new H=1 |
| ClearSpeechNet-ASR (ours, v2) | 1.28% (48; H=0)<br>-0.03 pp [-0.19, +0.11]; new H=0 | 1.66% (62; H=0)<br>+0.08 pp [-0.08, +0.23]; new H=0 | 1.77% (66; H=0)<br>-0.05 pp [-0.21, +0.08]; new H=0 | 3.21% (120; H=2)<br>-0.13 pp [-1.65, +1.32]; new H=1 |
| ClearSpeechNet v3 (ours, 50 h) | 1.31% (49; H=0)<br>+0.00 pp [-0.08, +0.08]; new H=0 | 2.59% (97; H=1)<br>+1.02 pp [-0.19, +3.35]; new H=1 | 1.71% (64; H=0)<br>-0.11 pp [-0.29, +0.05]; new H=0 | 2.83% (106; H=1)<br>-0.51 pp [-1.93, +0.39]; new H=0 |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 1.31% (49; H=0)<br>+0.00 pp [-0.08, +0.08]; new H=0 | 2.65% (99; H=1)<br>+1.07 pp [-0.08, +3.37]; new H=1 | 1.66% (62; H=0)<br>-0.16 pp [-0.34, +0.00]; new H=0 | 3.02% (113; H=3)<br>-0.32 pp [-1.92, +1.17]; new H=1 |

Cells: insertion rate = insertions / reference words (total insertions; H = utterances flagged as hallucinated: an n-gram (n <= 4) repeated >= 4 times in a row, or >= 10 insertions and >= 50% of the reference length). For enhancers: change in insertion rate vs. no enhancement in percentage points (+ = more insertions) with paired-bootstrap 95% CI; \* = CI excludes 0; \*\* = Holm-significant; new H = utterances hallucinated with the enhancer but not without it.

### Sensitivity: without hallucinated utterances

Excluded 17 (utterance, condition) pairs flagged as hallucinated under any method (per condition: {'snr20': 2, 'snr10': 1, 'snr0': 14}); the same pairs are dropped for every method so the comparison stays paired. IDs in `ar_test_sensitivity_excluded.csv`. The main table above (all utterances) is primary.

| Method | Clean | 20 dB | 10 dB | 0 dB |
|---|---|---|---|---|
| No enhancement | 27.1 / 9.2 | 27.8 / 8.5 | 31.6 / 10.9 | 42.4 / 16.4 |
| Spectral gating | 26.5 / 8.0<br>+2.0% [-1, +5] | 27.8 / 8.5<br>+0.0% [-2, +2] | 31.5 / 10.0<br>+0.3% [-2, +3] | 42.4 / 17.6<br>-0.1% [-2, +2] |
| DeepFilterNet2 | 27.1 / 9.2<br>-0.1% [-3, +3] | 28.4 / 9.0<br>-1.8% [-5, +2] | 34.3 / 11.6<br>-8.5% [-13, -4] \*\* | 48.9 / 22.7<br>-15.2% [-20, -10] \*\* |
| Resample-only control | 26.5 / 8.9<br>+2.3% [+0, +5] \* | 27.8 / 8.5<br>+0.3% [-1, +2] | 31.2 / 10.8<br>+1.3% [-1, +3] | 42.2 / 17.6<br>+0.5% [-1, +2] |
| ClearSpeechNet (ours) | 26.6 / 8.0<br>+1.8% [-1, +5] | 28.0 / 8.5<br>-0.6% [-2, +1] | 31.7 / 11.1<br>-0.2% [-2, +2] | 42.7 / 17.7<br>-0.7% [-2, +1] |
| ClearSpeechNet-ASR (ours, v2) | 26.3 / 8.0<br>+2.9% [+0, +6] \* | 28.1 / 8.5<br>-0.8% [-3, +1] | 32.1 / 11.3<br>-1.4% [-3, +0] | 42.6 / 17.7<br>-0.3% [-2, +1] |
| ClearSpeechNet v3 (ours, 50 h) | 26.1 / 7.8<br>+3.7% [+1, +7] \* | 27.6 / 8.4<br>+1.1% [-1, +3] | 31.2 / 10.2<br>+1.4% [-1, +3] | 42.2 / 17.5<br>+0.5% [-1, +2] |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 26.7 / 9.1<br>+1.3% [-0, +3] | 27.8 / 8.5<br>+0.0% [-1, +1] | 31.6 / 11.2<br>+0.0% [-2, +2] | 42.2 / 17.4<br>+0.6% [-1, +2] |

Cells: WER / CER (%); for enhancers, relative WER change vs. no enhancement (+ = fewer errors) with its paired-bootstrap 95% CI. \* = CI excludes 0; \*\* = also significant after Holm correction over all comparisons of this language and split.

### Proposal target (>= 10% relative WER reduction, mean of 10 dB and 0 dB)

| method | rel_wer_reduction_snr10 | rel_wer_reduction_snr0 | average | meets_10pct_target |
|---|---|---|---|---|
| ClearSpeechNet (ours) | -1.18% | -0.59% | -0.88% | False |
| ClearSpeechNet-ASR (ours, v2) | -1.76% | 0.06% | -0.85% | False |
| ClearSpeechNet v3 (ours, 50 h) | 1.34% | 2.36% | 1.85% | False |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 0.00% | 0.88% | 0.44% | False |
| DeepFilterNet2 | -8.66% | -48.85% | -28.75% | False |
| Resample-only control | 1.26% | 1.00% | 1.13% | False |
| Spectral gating | 0.25% | 1.59% | 0.92% | False |

### By noise category

| condition | noise_category | method | n_utterances | wer | cer |
|---|---|---|---|---|---|
| snr20 | background | ClearSpeechNet (ours) | 100 | 26.83% | 7.87% |
| snr20 | background | ClearSpeechNet-ASR (ours, v2) | 100 | 26.88% | 7.91% |
| snr20 | background | ClearSpeechNet v3 (ours, 50 h) | 100 | 28.94% | 10.04% |
| snr20 | background | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 28.68% | 9.96% |
| snr20 | background | DeepFilterNet2 | 100 | 27.68% | 8.41% |
| snr20 | background | No enhancement | 100 | 27.04% | 7.94% |
| snr20 | background | Resample-only control | 100 | 26.88% | 8.00% |
| snr20 | background | Spectral gating | 100 | 28.94% | 10.12% |
| snr20 | other_noise | ClearSpeechNet (ours) | 100 | 29.59% | 9.25% |
| snr20 | other_noise | ClearSpeechNet-ASR (ours, v2) | 100 | 29.64% | 9.29% |
| snr20 | other_noise | ClearSpeechNet v3 (ours, 50 h) | 100 | 28.61% | 9.05% |
| snr20 | other_noise | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 29.53% | 9.29% |
| snr20 | other_noise | DeepFilterNet2 | 100 | 30.46% | 10.08% |
| snr20 | other_noise | No enhancement | 100 | 29.04% | 9.13% |
| snr20 | other_noise | Resample-only control | 100 | 29.04% | 9.11% |
| snr20 | other_noise | Spectral gating | 100 | 29.04% | 9.11% |
| snr10 | background | ClearSpeechNet (ours) | 100 | 30.79% | 11.69% |
| snr10 | background | ClearSpeechNet-ASR (ours, v2) | 100 | 31.15% | 11.86% |
| snr10 | background | ClearSpeechNet v3 (ours, 50 h) | 100 | 30.10% | 9.81% |
| snr10 | background | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 30.05% | 11.57% |
| snr10 | background | DeepFilterNet2 | 100 | 32.58% | 10.40% |
| snr10 | background | No enhancement | 100 | 30.31% | 11.14% |
| snr10 | background | Resample-only control | 100 | 30.31% | 11.20% |
| snr10 | background | Spectral gating | 100 | 30.10% | 9.30% |
| snr10 | other_noise | ClearSpeechNet (ours) | 100 | 33.66% | 11.20% |
| snr10 | other_noise | ClearSpeechNet-ASR (ours, v2) | 100 | 33.66% | 10.96% |
| snr10 | other_noise | ClearSpeechNet v3 (ours, 50 h) | 100 | 32.74% | 10.70% |
| snr10 | other_noise | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 33.66% | 10.92% |
| snr10 | other_noise | DeepFilterNet2 | 100 | 36.64% | 13.12% |
| snr10 | other_noise | No enhancement | 100 | 33.39% | 10.84% |
| snr10 | other_noise | Resample-only control | 100 | 32.57% | 10.58% |
| snr10 | other_noise | Spectral gating | 100 | 33.44% | 10.94% |
| snr0 | background | ClearSpeechNet (ours) | 100 | 39.85% | 16.37% |
| snr0 | background | ClearSpeechNet-ASR (ours, v2) | 100 | 39.22% | 16.13% |
| snr0 | background | ClearSpeechNet v3 (ours, 50 h) | 100 | 38.90% | 15.93% |
| snr0 | background | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 39.22% | 15.99% |
| snr0 | background | DeepFilterNet2 | 100 | 52.24% | 25.13% |
| snr0 | background | No enhancement | 100 | 39.27% | 16.22% |
| snr0 | background | Resample-only control | 100 | 39.80% | 16.35% |
| snr0 | background | Spectral gating | 100 | 39.33% | 16.14% |
| snr0 | other_noise | ClearSpeechNet (ours) | 100 | 51.52% | 26.13% |
| snr0 | other_noise | ClearSpeechNet-ASR (ours, v2) | 100 | 51.57% | 26.22% |
| snr0 | other_noise | ClearSpeechNet v3 (ours, 50 h) | 100 | 49.78% | 23.28% |
| snr0 | other_noise | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 50.81% | 26.00% |
| snr0 | other_noise | DeepFilterNet2 | 100 | 83.17% | 48.86% |
| snr0 | other_noise | No enhancement | 100 | 51.57% | 23.09% |
| snr0 | other_noise | Resample-only control | 100 | 50.11% | 24.82% |
| snr0 | other_noise | Spectral gating | 100 | 50.05% | 23.58% |

## English - dev (librispeech, 200 utterances)

![WER vs SNR](figures/wer_vs_snr_en_dev.png)

### Main table

| Method | Clean | 20 dB | 10 dB | 0 dB |
|---|---|---|---|---|
| No enhancement | 3.9 / 1.6 | 4.1 / 1.7 | 5.4 / 2.3 | 16.1 / 9.0 |
| Spectral gating | 5.6 / 3.0<br>-43.4% [-150, +4] | 4.2 / 1.7<br>-3.0% [-8, +2] | 5.2 / 2.3<br>+3.2% [-3, +10] | 16.0 / 8.9<br>+0.6% [-3, +4] |
| DeepFilterNet2 | 4.8 / 2.2<br>-23.3% [-66, -1] \* | 4.5 / 1.9<br>-10.2% [-20, -2] \* | 7.0 / 3.2<br>-29.2% [-48, -15] \*\* | 23.0 / 13.4<br>-43.3% [-57, -31] \*\* |
| Resample-only control | 4.1 / 1.7<br>-4.4% [-11, -1] \* | 4.1 / 1.7<br>-1.2% [-5, +2] | 5.5 / 2.4<br>-2.7% [-6, +0] | 16.2 / 9.1<br>-1.1% [-4, +2] |
| ClearSpeechNet (ours) | 5.5 / 2.9<br>-41.5% [-141, +4] | 4.5 / 1.8<br>-10.2% [-19, -4] \*\* | 5.5 / 2.4<br>-2.3% [-10, +5] | 15.6 / 8.4<br>+2.9% [-4, +10] |
| ClearSpeechNet-ASR (ours, v2) | 3.9 / 1.6<br>-0.6% [-3, +2] | 4.4 / 1.8<br>-7.2% [-14, -2] \* | 5.5 / 2.3<br>-1.8% [-8, +3] | 15.3 / 8.4<br>+4.6% [+0, +9] \* |
| ClearSpeechNet v3 (ours, 50 h) | 3.9 / 1.6<br>-0.6% [-2, +0] | 4.2 / 1.7<br>-3.0% [-7, +1] | 5.4 / 2.3<br>+0.0% [-5, +4] | 15.5 / 8.7<br>+3.2% [+1, +6] \* |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 3.9 / 1.6<br>+0.0% [+0, +0] | 4.2 / 1.7<br>-2.4% [-6, +1] | 5.3 / 2.3<br>+1.8% [-2, +6] | 15.4 / 8.6<br>+4.3% [+1, +7] \*\* |

Cells: WER / CER (%); for enhancers, relative WER change vs. no enhancement (+ = fewer errors) with its paired-bootstrap 95% CI. \* = CI excludes 0; \*\* = also significant after Holm correction over all comparisons of this language and split.

### Corpus WER / CER

| condition | method | n_utterances | wer | wer_ci_low | wer_ci_high | cer | substitutions | deletions | insertions | reference_words | enhancement_rtf | total_rtf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | ClearSpeechNet (ours) | 200 | 5.54% | 3.27% | 9.48% | 2.92% | 124 | 24 | 77 | 4058 | 0.005 | 0.140 |
| clean | ClearSpeechNet-ASR (ours, v2) | 200 | 3.94% | 3.23% | 4.61% | 1.64% | 125 | 24 | 11 | 4058 | 0.005 | 0.136 |
| clean | ClearSpeechNet v3 (ours, 50 h) | 200 | 3.94% | 3.24% | 4.64% | 1.64% | 126 | 24 | 10 | 4058 | 0.005 | 0.141 |
| clean | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 200 | 3.92% | 3.22% | 4.62% | 1.64% | 125 | 24 | 10 | 4058 | 0.005 | 0.154 |
| clean | DeepFilterNet2 | 200 | 4.83% | 3.56% | 6.62% | 2.21% | 134 | 24 | 38 | 4058 | 0.188 | 0.317 |
| clean | No enhancement | 200 | 3.92% | 3.22% | 4.62% | 1.64% | 125 | 24 | 10 | 4058 | 0.000 | 0.133 |
| clean | Resample-only control | 200 | 4.09% | 3.33% | 4.82% | 1.71% | 129 | 25 | 12 | 4058 | 0.000 | 0.132 |
| clean | Spectral gating | 200 | 5.62% | 3.26% | 9.74% | 3.01% | 123 | 24 | 81 | 4058 | 0.007 | 0.142 |
| snr20 | ClearSpeechNet (ours) | 200 | 4.51% | 3.75% | 5.32% | 1.85% | 141 | 23 | 19 | 4058 | 0.005 | 0.136 |
| snr20 | ClearSpeechNet-ASR (ours, v2) | 200 | 4.39% | 3.61% | 5.16% | 1.82% | 139 | 23 | 16 | 4058 | 0.005 | 0.135 |
| snr20 | ClearSpeechNet v3 (ours, 50 h) | 200 | 4.21% | 3.44% | 4.92% | 1.75% | 134 | 23 | 14 | 4058 | 0.005 | 0.140 |
| snr20 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 200 | 4.19% | 3.40% | 4.90% | 1.72% | 133 | 23 | 14 | 4058 | 0.005 | 0.150 |
| snr20 | DeepFilterNet2 | 200 | 4.51% | 3.67% | 5.27% | 1.88% | 144 | 27 | 12 | 4058 | 0.013 | 0.142 |
| snr20 | No enhancement | 200 | 4.09% | 3.33% | 4.81% | 1.69% | 130 | 23 | 13 | 4058 | 0.000 | 0.132 |
| snr20 | Resample-only control | 200 | 4.14% | 3.38% | 4.86% | 1.70% | 132 | 23 | 13 | 4058 | 0.000 | 0.131 |
| snr20 | Spectral gating | 200 | 4.21% | 3.42% | 4.94% | 1.70% | 135 | 24 | 12 | 4058 | 0.007 | 0.139 |
| snr10 | ClearSpeechNet (ours) | 200 | 5.52% | 4.64% | 6.40% | 2.36% | 175 | 26 | 23 | 4058 | 0.005 | 0.135 |
| snr10 | ClearSpeechNet-ASR (ours, v2) | 200 | 5.50% | 4.62% | 6.44% | 2.35% | 172 | 28 | 23 | 4058 | 0.005 | 0.135 |
| snr10 | ClearSpeechNet v3 (ours, 50 h) | 200 | 5.40% | 4.50% | 6.30% | 2.31% | 171 | 26 | 22 | 4058 | 0.005 | 0.139 |
| snr10 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 200 | 5.30% | 4.40% | 6.20% | 2.29% | 168 | 26 | 21 | 4058 | 0.005 | 0.151 |
| snr10 | DeepFilterNet2 | 200 | 6.97% | 5.83% | 8.15% | 3.23% | 220 | 38 | 25 | 4058 | 0.013 | 0.142 |
| snr10 | No enhancement | 200 | 5.40% | 4.49% | 6.34% | 2.32% | 170 | 27 | 22 | 4058 | 0.000 | 0.131 |
| snr10 | Resample-only control | 200 | 5.54% | 4.61% | 6.45% | 2.40% | 174 | 28 | 23 | 4058 | 0.000 | 0.131 |
| snr10 | Spectral gating | 200 | 5.22% | 4.32% | 6.17% | 2.27% | 165 | 27 | 20 | 4058 | 0.007 | 0.139 |
| snr0 | ClearSpeechNet (ours) | 200 | 15.60% | 13.02% | 18.35% | 8.44% | 470 | 73 | 90 | 4058 | 0.005 | 0.136 |
| snr0 | ClearSpeechNet-ASR (ours, v2) | 200 | 15.33% | 12.69% | 17.98% | 8.42% | 466 | 76 | 80 | 4058 | 0.005 | 0.135 |
| snr0 | ClearSpeechNet v3 (ours, 50 h) | 200 | 15.55% | 12.72% | 18.42% | 8.65% | 474 | 89 | 68 | 4058 | 0.005 | 0.139 |
| snr0 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 200 | 15.38% | 12.58% | 18.17% | 8.59% | 470 | 91 | 63 | 4058 | 0.005 | 0.151 |
| snr0 | DeepFilterNet2 | 200 | 23.02% | 19.51% | 26.86% | 13.40% | 690 | 109 | 135 | 4058 | 0.013 | 0.144 |
| snr0 | No enhancement | 200 | 16.07% | 13.30% | 18.91% | 8.96% | 492 | 84 | 76 | 4058 | 0.000 | 0.131 |
| snr0 | Resample-only control | 200 | 16.24% | 13.45% | 19.18% | 9.13% | 498 | 86 | 75 | 4058 | 0.000 | 0.131 |
| snr0 | Spectral gating | 200 | 15.97% | 13.11% | 18.84% | 8.87% | 482 | 95 | 71 | 4058 | 0.007 | 0.138 |

### Enhancement vs. un-enhanced input (paired bootstrap)

| condition | method | baseline_wer | system_wer | relative_wer_reduction | relative_wer_reduction_ci_low | relative_wer_reduction_ci_high | p_system_not_better |
|---|---|---|---|---|---|---|---|
| clean | ClearSpeechNet (ours) | 3.92% | 5.54% | -41.51% | -141.45% | 3.78% | 0.748 |
| clean | ClearSpeechNet-ASR (ours, v2) | 3.92% | 3.94% | -0.63% | -3.39% | 2.21% | 0.739 |
| clean | ClearSpeechNet v3 (ours, 50 h) | 3.92% | 3.94% | -0.63% | -2.07% | 0.00% | 1.000 |
| clean | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 3.92% | 3.92% | 0.00% | 0.00% | 0.00% | 1.000 |
| clean | DeepFilterNet2 | 3.92% | 4.83% | -23.27% | -66.44% | -1.23% | 0.993 |
| clean | Resample-only control | 3.92% | 4.09% | -4.40% | -10.81% | -0.58% | 1.000 |
| clean | Spectral gating | 3.92% | 5.62% | -43.40% | -149.74% | 3.97% | 0.667 |
| snr20 | ClearSpeechNet (ours) | 4.09% | 4.51% | -10.24% | -18.52% | -3.98% | 1.000 |
| snr20 | ClearSpeechNet-ASR (ours, v2) | 4.09% | 4.39% | -7.23% | -13.77% | -1.74% | 0.996 |
| snr20 | ClearSpeechNet v3 (ours, 50 h) | 4.09% | 4.21% | -3.01% | -7.14% | 0.58% | 0.959 |
| snr20 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 4.09% | 4.19% | -2.41% | -6.00% | 0.63% | 0.951 |
| snr20 | DeepFilterNet2 | 4.09% | 4.51% | -10.24% | -19.75% | -1.77% | 0.995 |
| snr20 | Resample-only control | 4.09% | 4.14% | -1.20% | -4.55% | 2.09% | 0.801 |
| snr20 | Spectral gating | 4.09% | 4.21% | -3.01% | -8.19% | 2.22% | 0.903 |
| snr10 | ClearSpeechNet (ours) | 5.40% | 5.52% | -2.28% | -10.45% | 5.06% | 0.717 |
| snr10 | ClearSpeechNet-ASR (ours, v2) | 5.40% | 5.50% | -1.83% | -7.62% | 3.39% | 0.786 |
| snr10 | ClearSpeechNet v3 (ours, 50 h) | 5.40% | 5.40% | 0.00% | -4.58% | 4.04% | 0.518 |
| snr10 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 5.40% | 5.30% | 1.83% | -2.12% | 6.06% | 0.197 |
| snr10 | DeepFilterNet2 | 5.40% | 6.97% | -29.22% | -47.56% | -15.18% | 1.000 |
| snr10 | Resample-only control | 5.40% | 5.54% | -2.74% | -6.03% | 0.00% | 0.989 |
| snr10 | Spectral gating | 5.40% | 5.22% | 3.20% | -2.73% | 9.69% | 0.157 |
| snr0 | ClearSpeechNet (ours) | 16.07% | 15.60% | 2.91% | -4.01% | 9.81% | 0.212 |
| snr0 | ClearSpeechNet-ASR (ours, v2) | 16.07% | 15.33% | 4.60% | 0.17% | 9.15% | 0.021 |
| snr0 | ClearSpeechNet v3 (ours, 50 h) | 16.07% | 15.55% | 3.22% | 0.70% | 6.19% | 0.004 |
| snr0 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 16.07% | 15.38% | 4.29% | 1.33% | 7.50% | 0.001 |
| snr0 | DeepFilterNet2 | 16.07% | 23.02% | -43.25% | -56.79% | -31.16% | 1.000 |
| snr0 | Resample-only control | 16.07% | 16.24% | -1.07% | -4.46% | 2.18% | 0.755 |
| snr0 | Spectral gating | 16.07% | 15.97% | 0.61% | -3.17% | 4.01% | 0.376 |

### Insertions and hallucinations

| Method | Clean | 20 dB | 10 dB | 0 dB |
|---|---|---|---|---|
| No enhancement | 0.25% (10; H=0) | 0.32% (13; H=0) | 0.54% (22; H=0) | 1.87% (76; H=0) |
| Spectral gating | 2.00% (81; H=1)<br>+1.75 pp [-0.07, +5.63]; new H=1 | 0.30% (12; H=0)<br>-0.02 pp [-0.11, +0.05]; new H=0 | 0.49% (20; H=0)<br>-0.05 pp [-0.17, +0.07]; new H=0 | 1.75% (71; H=0)<br>-0.12 pp [-0.46, +0.21]; new H=0 |
| DeepFilterNet2 | 0.94% (38; H=1)<br>+0.69 pp [-0.03, +2.19]; new H=1 | 0.30% (12; H=0)<br>-0.02 pp [-0.16, +0.12]; new H=0 | 0.62% (25; H=0)<br>+0.07 pp [-0.12, +0.25]; new H=0 | 3.33% (135; H=0)<br>+1.45 pp [+0.67, +2.22] \*\*; new H=0 |
| Resample-only control | 0.30% (12; H=0)<br>+0.05 pp [+0.00, +0.13]; new H=0 | 0.32% (13; H=0)<br>+0.00 pp [-0.07, +0.07]; new H=0 | 0.57% (23; H=0)<br>+0.02 pp [+0.00, +0.08]; new H=0 | 1.85% (75; H=0)<br>-0.02 pp [-0.26, +0.22]; new H=0 |
| ClearSpeechNet (ours) | 1.90% (77; H=1)<br>+1.65 pp [-0.05, +5.32]; new H=1 | 0.47% (19; H=0)<br>+0.15 pp [+0.00, +0.31]; new H=0 | 0.57% (23; H=0)<br>+0.02 pp [-0.14, +0.18]; new H=0 | 2.22% (90; H=0)<br>+0.34 pp [-0.10, +0.75]; new H=0 |
| ClearSpeechNet-ASR (ours, v2) | 0.27% (11; H=0)<br>+0.02 pp [+0.00, +0.08]; new H=0 | 0.39% (16; H=0)<br>+0.07 pp [-0.02, +0.18]; new H=0 | 0.57% (23; H=0)<br>+0.02 pp [-0.10, +0.15]; new H=0 | 1.97% (80; H=0)<br>+0.10 pp [-0.10, +0.32]; new H=0 |
| ClearSpeechNet v3 (ours, 50 h) | 0.25% (10; H=0)<br>+0.00 pp [+0.00, +0.00]; new H=0 | 0.34% (14; H=0)<br>+0.02 pp [-0.05, +0.10]; new H=0 | 0.54% (22; H=0)<br>+0.00 pp [-0.10, +0.10]; new H=0 | 1.68% (68; H=0)<br>-0.20 pp [-0.43, +0.00]; new H=0 |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 0.25% (10; H=0)<br>+0.00 pp [+0.00, +0.00]; new H=0 | 0.34% (14; H=0)<br>+0.02 pp [+0.00, +0.08]; new H=0 | 0.52% (21; H=0)<br>-0.02 pp [-0.10, +0.05]; new H=0 | 1.55% (63; H=0)<br>-0.32 pp [-0.54, -0.14] \*\*; new H=0 |

Cells: insertion rate = insertions / reference words (total insertions; H = utterances flagged as hallucinated: an n-gram (n <= 4) repeated >= 4 times in a row, or >= 10 insertions and >= 50% of the reference length). For enhancers: change in insertion rate vs. no enhancement in percentage points (+ = more insertions) with paired-bootstrap 95% CI; \* = CI excludes 0; \*\* = Holm-significant; new H = utterances hallucinated with the enhancer but not without it.

### Sensitivity: without hallucinated utterances

Excluded 2 (utterance, condition) pairs flagged as hallucinated under any method (per condition: {'clean': 2}); the same pairs are dropped for every method so the comparison stays paired. IDs in `en_dev_sensitivity_excluded.csv`. The main table above (all utterances) is primary.

| Method | Clean | 20 dB | 10 dB | 0 dB |
|---|---|---|---|---|
| No enhancement | 3.9 / 1.6 | 4.1 / 1.7 | 5.4 / 2.3 | 16.1 / 9.0 |
| Spectral gating | 3.9 / 1.6<br>+1.9% [-1, +5] | 4.2 / 1.7<br>-3.0% [-8, +2] | 5.2 / 2.3<br>+3.2% [-3, +10] | 16.0 / 8.9<br>+0.6% [-3, +4] |
| DeepFilterNet2 | 4.2 / 1.7<br>-5.7% [-13, -1] \* | 4.5 / 1.9<br>-10.2% [-20, -2] \* | 7.0 / 3.2<br>-29.2% [-48, -15] \*\* | 23.0 / 13.4<br>-43.3% [-57, -31] \*\* |
| Resample-only control | 4.1 / 1.7<br>-4.5% [-11, -1] \* | 4.1 / 1.7<br>-1.2% [-5, +2] | 5.5 / 2.4<br>-2.7% [-6, +0] | 16.2 / 9.1<br>-1.1% [-4, +2] |
| ClearSpeechNet (ours) | 3.9 / 1.6<br>+1.3% [-1, +4] | 4.5 / 1.8<br>-10.2% [-19, -4] \*\* | 5.5 / 2.4<br>-2.3% [-10, +5] | 15.6 / 8.4<br>+2.9% [-4, +10] |
| ClearSpeechNet-ASR (ours, v2) | 4.0 / 1.6<br>-0.6% [-3, +2] | 4.4 / 1.8<br>-7.2% [-14, -2] \* | 5.5 / 2.3<br>-1.8% [-8, +3] | 15.3 / 8.4<br>+4.6% [+0, +9] \* |
| ClearSpeechNet v3 (ours, 50 h) | 4.0 / 1.6<br>-0.6% [-2, +0] | 4.2 / 1.7<br>-3.0% [-7, +1] | 5.4 / 2.3<br>+0.0% [-5, +4] | 15.5 / 8.7<br>+3.2% [+1, +6] \* |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 3.9 / 1.6<br>+0.0% [+0, +0] | 4.2 / 1.7<br>-2.4% [-6, +1] | 5.3 / 2.3<br>+1.8% [-2, +6] | 15.4 / 8.6<br>+4.3% [+1, +7] \*\* |

Cells: WER / CER (%); for enhancers, relative WER change vs. no enhancement (+ = fewer errors) with its paired-bootstrap 95% CI. \* = CI excludes 0; \*\* = also significant after Holm correction over all comparisons of this language and split.

### Proposal target (>= 10% relative WER reduction, mean of 10 dB and 0 dB)

| method | rel_wer_reduction_snr10 | rel_wer_reduction_snr0 | average | meets_10pct_target |
|---|---|---|---|---|
| ClearSpeechNet (ours) | -2.28% | 2.91% | 0.32% | False |
| ClearSpeechNet-ASR (ours, v2) | -1.83% | 4.60% | 1.39% | False |
| ClearSpeechNet v3 (ours, 50 h) | 0.00% | 3.22% | 1.61% | False |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 1.83% | 4.29% | 3.06% | False |
| DeepFilterNet2 | -29.22% | -43.25% | -36.24% | False |
| Resample-only control | -2.74% | -1.07% | -1.91% | False |
| Spectral gating | 3.20% | 0.61% | 1.90% | False |

_Target is defined on the held-out test set; this is a development-set check._

### By noise category

| condition | noise_category | method | n_utterances | wer | cer |
|---|---|---|---|---|---|
| snr20 | background | ClearSpeechNet (ours) | 100 | 4.63% | 1.90% |
| snr20 | background | ClearSpeechNet-ASR (ours, v2) | 100 | 4.54% | 1.84% |
| snr20 | background | ClearSpeechNet v3 (ours, 50 h) | 100 | 4.49% | 1.83% |
| snr20 | background | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 4.49% | 1.78% |
| snr20 | background | DeepFilterNet2 | 100 | 4.58% | 1.86% |
| snr20 | background | No enhancement | 100 | 4.49% | 1.78% |
| snr20 | background | Resample-only control | 100 | 4.49% | 1.78% |
| snr20 | background | Spectral gating | 100 | 4.49% | 1.78% |
| snr20 | other_noise | ClearSpeechNet (ours) | 100 | 4.38% | 1.80% |
| snr20 | other_noise | ClearSpeechNet-ASR (ours, v2) | 100 | 4.23% | 1.80% |
| snr20 | other_noise | ClearSpeechNet v3 (ours, 50 h) | 100 | 3.92% | 1.67% |
| snr20 | other_noise | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 3.87% | 1.65% |
| snr20 | other_noise | DeepFilterNet2 | 100 | 4.43% | 1.90% |
| snr20 | other_noise | No enhancement | 100 | 3.67% | 1.59% |
| snr20 | other_noise | Resample-only control | 100 | 3.77% | 1.61% |
| snr20 | other_noise | Spectral gating | 100 | 3.92% | 1.62% |
| snr10 | background | ClearSpeechNet (ours) | 100 | 5.49% | 2.21% |
| snr10 | background | ClearSpeechNet-ASR (ours, v2) | 100 | 5.49% | 2.19% |
| snr10 | background | ClearSpeechNet v3 (ours, 50 h) | 100 | 5.30% | 2.12% |
| snr10 | background | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 5.21% | 2.10% |
| snr10 | background | DeepFilterNet2 | 100 | 6.30% | 2.90% |
| snr10 | background | No enhancement | 100 | 5.21% | 2.15% |
| snr10 | background | Resample-only control | 100 | 5.44% | 2.24% |
| snr10 | background | Spectral gating | 100 | 5.21% | 2.12% |
| snr10 | other_noise | ClearSpeechNet (ours) | 100 | 5.55% | 2.51% |
| snr10 | other_noise | ClearSpeechNet-ASR (ours, v2) | 100 | 5.50% | 2.51% |
| snr10 | other_noise | ClearSpeechNet v3 (ours, 50 h) | 100 | 5.50% | 2.51% |
| snr10 | other_noise | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 5.40% | 2.49% |
| snr10 | other_noise | DeepFilterNet2 | 100 | 7.69% | 3.57% |
| snr10 | other_noise | No enhancement | 100 | 5.60% | 2.50% |
| snr10 | other_noise | Resample-only control | 100 | 5.65% | 2.57% |
| snr10 | other_noise | Spectral gating | 100 | 5.24% | 2.42% |
| snr0 | background | ClearSpeechNet (ours) | 100 | 13.71% | 7.39% |
| snr0 | background | ClearSpeechNet-ASR (ours, v2) | 100 | 13.23% | 7.34% |
| snr0 | background | ClearSpeechNet v3 (ours, 50 h) | 100 | 13.13% | 7.34% |
| snr0 | background | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 12.94% | 7.17% |
| snr0 | background | DeepFilterNet2 | 100 | 20.49% | 12.00% |
| snr0 | background | No enhancement | 100 | 13.61% | 7.57% |
| snr0 | background | Resample-only control | 100 | 13.42% | 7.46% |
| snr0 | background | Spectral gating | 100 | 13.75% | 7.74% |
| snr0 | other_noise | ClearSpeechNet (ours) | 100 | 17.62% | 9.51% |
| snr0 | other_noise | ClearSpeechNet-ASR (ours, v2) | 100 | 17.57% | 9.52% |
| snr0 | other_noise | ClearSpeechNet v3 (ours, 50 h) | 100 | 18.13% | 10.01% |
| snr0 | other_noise | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 17.97% | 10.04% |
| snr0 | other_noise | DeepFilterNet2 | 100 | 25.71% | 14.85% |
| snr0 | other_noise | No enhancement | 100 | 18.69% | 10.39% |
| snr0 | other_noise | Resample-only control | 100 | 19.25% | 10.86% |
| snr0 | other_noise | Spectral gating | 100 | 18.33% | 10.03% |

## English - test (librispeech, 200 utterances)

![WER vs SNR](figures/wer_vs_snr_en_test.png)

### Main table

| Method | Clean | 20 dB | 10 dB | 0 dB |
|---|---|---|---|---|
| No enhancement | 3.4 / 1.3 | 3.4 / 1.3 | 4.3 / 1.7 | 8.8 / 4.6 |
| Spectral gating | 3.5 / 1.4<br>-5.4% [-13, -1] \* | 3.5 / 1.3<br>-4.7% [-11, +1] | 4.6 / 1.9<br>-5.8% [-13, -0] \* | 9.2 / 4.8<br>-3.9% [-11, +2] |
| DeepFilterNet2 | 3.3 / 1.3<br>+0.7% [-5, +5] | 4.1 / 1.6<br>-20.3% [-35, -8] \*\* | 5.4 / 2.5<br>-24.9% [-39, -12] \*\* | 17.6 / 11.3<br>-98.7% [-202, -45] \*\* |
| Resample-only control | 3.4 / 1.3<br>-0.7% [-3, +2] | 3.4 / 1.3<br>-2.0% [-7, +1] | 4.4 / 1.8<br>-2.1% [-5, +0] | 9.2 / 4.8<br>-4.1% [-10, +1] |
| ClearSpeechNet (ours) | 3.4 / 1.3<br>-0.7% [-7, +4] | 3.6 / 1.4<br>-7.4% [-15, -1] \* | 4.4 / 1.8<br>-2.1% [-8, +5] | 9.9 / 5.4<br>-12.4% [-21, -4] \*\* |
| ClearSpeechNet-ASR (ours, v2) | 3.3 / 1.3<br>+0.7% [-2, +4] | 3.5 / 1.3<br>-3.4% [-9, +1] | 4.3 / 1.8<br>+0.0% [-4, +4] | 9.4 / 4.9<br>-6.2% [-12, +0] |
| ClearSpeechNet v3 (ours, 50 h) | 3.4 / 1.3<br>+0.0% [+0, +0] | 3.4 / 1.3<br>-2.0% [-7, +1] | 4.4 / 1.8<br>-1.6% [-6, +2] | 8.7 / 4.5<br>+1.0% [-3, +5] |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 3.4 / 1.3<br>+0.0% [+0, +0] | 3.4 / 1.3<br>-0.7% [-4, +2] | 4.3 / 1.8<br>+0.0% [-4, +4] | 8.8 / 4.6<br>+0.5% [-3, +5] |

Cells: WER / CER (%); for enhancers, relative WER change vs. no enhancement (+ = fewer errors) with its paired-bootstrap 95% CI. \* = CI excludes 0; \*\* = also significant after Holm correction over all comparisons of this language and split.

### Corpus WER / CER

| condition | method | n_utterances | wer | wer_ci_low | wer_ci_high | cer | substitutions | deletions | insertions | reference_words | enhancement_rtf | total_rtf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | ClearSpeechNet (ours) | 200 | 3.38% | 2.70% | 4.06% | 1.32% | 110 | 25 | 13 | 4378 | 0.006 | 0.157 |
| clean | ClearSpeechNet-ASR (ours, v2) | 200 | 3.33% | 2.68% | 4.01% | 1.33% | 109 | 25 | 12 | 4378 | 0.005 | 0.131 |
| clean | ClearSpeechNet v3 (ours, 50 h) | 200 | 3.36% | 2.67% | 4.04% | 1.35% | 109 | 26 | 12 | 4378 | 0.005 | 0.132 |
| clean | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 200 | 3.36% | 2.67% | 4.04% | 1.34% | 109 | 26 | 12 | 4378 | 0.005 | 0.133 |
| clean | DeepFilterNet2 | 200 | 3.33% | 2.64% | 4.03% | 1.34% | 107 | 27 | 12 | 4378 | 0.197 | 0.348 |
| clean | No enhancement | 200 | 3.36% | 2.67% | 4.04% | 1.34% | 109 | 26 | 12 | 4378 | 0.000 | 0.130 |
| clean | Resample-only control | 200 | 3.38% | 2.71% | 4.05% | 1.35% | 110 | 26 | 12 | 4378 | 0.000 | 0.141 |
| clean | Spectral gating | 200 | 3.54% | 2.86% | 4.23% | 1.41% | 115 | 27 | 13 | 4378 | 0.007 | 0.132 |
| snr20 | ClearSpeechNet (ours) | 200 | 3.63% | 2.93% | 4.32% | 1.39% | 122 | 24 | 13 | 4378 | 0.006 | 0.153 |
| snr20 | ClearSpeechNet-ASR (ours, v2) | 200 | 3.49% | 2.78% | 4.17% | 1.35% | 117 | 24 | 12 | 4378 | 0.005 | 0.130 |
| snr20 | ClearSpeechNet v3 (ours, 50 h) | 200 | 3.45% | 2.79% | 4.11% | 1.34% | 115 | 24 | 12 | 4378 | 0.005 | 0.131 |
| snr20 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 200 | 3.40% | 2.74% | 4.04% | 1.32% | 114 | 23 | 12 | 4378 | 0.005 | 0.132 |
| snr20 | DeepFilterNet2 | 200 | 4.07% | 3.29% | 4.82% | 1.62% | 130 | 33 | 15 | 4378 | 0.016 | 0.160 |
| snr20 | No enhancement | 200 | 3.38% | 2.68% | 4.06% | 1.34% | 113 | 23 | 12 | 4378 | 0.000 | 0.130 |
| snr20 | Resample-only control | 200 | 3.45% | 2.79% | 4.09% | 1.35% | 115 | 24 | 12 | 4378 | 0.000 | 0.139 |
| snr20 | Spectral gating | 200 | 3.54% | 2.81% | 4.21% | 1.35% | 118 | 24 | 13 | 4378 | 0.007 | 0.131 |
| snr10 | ClearSpeechNet (ours) | 200 | 4.41% | 3.50% | 5.35% | 1.79% | 152 | 26 | 15 | 4378 | 0.006 | 0.154 |
| snr10 | ClearSpeechNet-ASR (ours, v2) | 200 | 4.32% | 3.47% | 5.28% | 1.76% | 146 | 27 | 16 | 4378 | 0.005 | 0.131 |
| snr10 | ClearSpeechNet v3 (ours, 50 h) | 200 | 4.39% | 3.50% | 5.32% | 1.76% | 148 | 27 | 17 | 4378 | 0.005 | 0.131 |
| snr10 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 200 | 4.32% | 3.44% | 5.25% | 1.76% | 146 | 27 | 16 | 4378 | 0.005 | 0.133 |
| snr10 | DeepFilterNet2 | 200 | 5.39% | 4.38% | 6.49% | 2.50% | 179 | 37 | 20 | 4378 | 0.016 | 0.163 |
| snr10 | No enhancement | 200 | 4.32% | 3.46% | 5.27% | 1.74% | 144 | 28 | 17 | 4378 | 0.000 | 0.129 |
| snr10 | Resample-only control | 200 | 4.41% | 3.56% | 5.34% | 1.82% | 146 | 30 | 17 | 4378 | 0.000 | 0.139 |
| snr10 | Spectral gating | 200 | 4.57% | 3.69% | 5.47% | 1.88% | 151 | 31 | 18 | 4378 | 0.007 | 0.132 |
| snr0 | ClearSpeechNet (ours) | 200 | 9.94% | 8.03% | 11.88% | 5.36% | 319 | 64 | 52 | 4378 | 0.006 | 0.159 |
| snr0 | ClearSpeechNet-ASR (ours, v2) | 200 | 9.39% | 7.55% | 11.35% | 4.91% | 309 | 58 | 44 | 4378 | 0.005 | 0.130 |
| snr0 | ClearSpeechNet v3 (ours, 50 h) | 200 | 8.75% | 7.15% | 10.49% | 4.55% | 297 | 55 | 31 | 4378 | 0.005 | 0.130 |
| snr0 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 200 | 8.79% | 7.17% | 10.53% | 4.56% | 299 | 57 | 29 | 4378 | 0.005 | 0.131 |
| snr0 | DeepFilterNet2 | 200 | 17.57% | 12.34% | 26.91% | 11.30% | 457 | 102 | 210 | 4378 | 0.016 | 0.167 |
| snr0 | No enhancement | 200 | 8.84% | 7.19% | 10.59% | 4.60% | 295 | 60 | 32 | 4378 | 0.000 | 0.130 |
| snr0 | Resample-only control | 200 | 9.21% | 7.47% | 11.15% | 4.85% | 313 | 57 | 33 | 4378 | 0.000 | 0.137 |
| snr0 | Spectral gating | 200 | 9.18% | 7.46% | 11.10% | 4.78% | 306 | 54 | 42 | 4378 | 0.007 | 0.131 |

### Enhancement vs. un-enhanced input (paired bootstrap)

| condition | method | baseline_wer | system_wer | relative_wer_reduction | relative_wer_reduction_ci_low | relative_wer_reduction_ci_high | p_system_not_better |
|---|---|---|---|---|---|---|---|
| clean | ClearSpeechNet (ours) | 3.36% | 3.38% | -0.68% | -7.03% | 4.07% | 0.637 |
| clean | ClearSpeechNet-ASR (ours, v2) | 3.36% | 3.33% | 0.68% | -1.99% | 4.00% | 0.467 |
| clean | ClearSpeechNet v3 (ours, 50 h) | 3.36% | 3.36% | 0.00% | 0.00% | 0.00% | 1.000 |
| clean | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 3.36% | 3.36% | 0.00% | 0.00% | 0.00% | 1.000 |
| clean | DeepFilterNet2 | 3.36% | 3.33% | 0.68% | -4.58% | 5.26% | 0.450 |
| clean | Resample-only control | 3.36% | 3.38% | -0.68% | -3.47% | 1.65% | 0.819 |
| clean | Spectral gating | 3.36% | 3.54% | -5.44% | -13.11% | -0.60% | 0.991 |
| snr20 | ClearSpeechNet (ours) | 3.38% | 3.63% | -7.43% | -14.85% | -0.68% | 0.990 |
| snr20 | ClearSpeechNet-ASR (ours, v2) | 3.38% | 3.49% | -3.38% | -8.78% | 0.68% | 0.967 |
| snr20 | ClearSpeechNet v3 (ours, 50 h) | 3.38% | 3.45% | -2.03% | -6.85% | 1.30% | 0.903 |
| snr20 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 3.38% | 3.40% | -0.68% | -4.08% | 1.83% | 0.738 |
| snr20 | DeepFilterNet2 | 3.38% | 4.07% | -20.27% | -35.11% | -8.47% | 1.000 |
| snr20 | Resample-only control | 3.38% | 3.45% | -2.03% | -6.77% | 1.44% | 0.893 |
| snr20 | Spectral gating | 3.38% | 3.54% | -4.73% | -11.05% | 0.72% | 0.967 |
| snr10 | ClearSpeechNet (ours) | 4.32% | 4.41% | -2.12% | -8.38% | 4.71% | 0.781 |
| snr10 | ClearSpeechNet-ASR (ours, v2) | 4.32% | 4.32% | 0.00% | -4.05% | 4.06% | 0.534 |
| snr10 | ClearSpeechNet v3 (ours, 50 h) | 4.32% | 4.39% | -1.59% | -5.66% | 2.37% | 0.813 |
| snr10 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 4.32% | 4.32% | 0.00% | -3.83% | 3.90% | 0.547 |
| snr10 | DeepFilterNet2 | 4.32% | 5.39% | -24.87% | -39.40% | -12.02% | 1.000 |
| snr10 | Resample-only control | 4.32% | 4.41% | -2.12% | -5.14% | 0.44% | 0.974 |
| snr10 | Spectral gating | 4.32% | 4.57% | -5.82% | -12.90% | -0.50% | 0.985 |
| snr0 | ClearSpeechNet (ours) | 8.84% | 9.94% | -12.40% | -21.10% | -4.23% | 1.000 |
| snr0 | ClearSpeechNet-ASR (ours, v2) | 8.84% | 9.39% | -6.20% | -12.00% | 0.00% | 0.979 |
| snr0 | ClearSpeechNet v3 (ours, 50 h) | 8.84% | 8.75% | 1.03% | -2.58% | 4.74% | 0.284 |
| snr0 | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 8.84% | 8.79% | 0.52% | -3.26% | 4.51% | 0.397 |
| snr0 | DeepFilterNet2 | 8.84% | 17.57% | -98.71% | -202.12% | -44.89% | 1.000 |
| snr0 | Resample-only control | 8.84% | 9.21% | -4.13% | -9.55% | 1.11% | 0.948 |
| snr0 | Spectral gating | 8.84% | 9.18% | -3.88% | -10.60% | 2.33% | 0.890 |

### Insertions and hallucinations

| Method | Clean | 20 dB | 10 dB | 0 dB |
|---|---|---|---|---|
| No enhancement | 0.27% (12; H=0) | 0.27% (12; H=0) | 0.39% (17; H=0) | 0.73% (32; H=0) |
| Spectral gating | 0.30% (13; H=0)<br>+0.02 pp [+0.00, +0.08]; new H=0 | 0.30% (13; H=0)<br>+0.02 pp [+0.00, +0.07]; new H=0 | 0.41% (18; H=0)<br>+0.02 pp [+0.00, +0.07]; new H=0 | 0.96% (42; H=0)<br>+0.23 pp [+0.02, +0.45] \*; new H=0 |
| DeepFilterNet2 | 0.27% (12; H=0)<br>+0.00 pp [+0.00, +0.00]; new H=0 | 0.34% (15; H=0)<br>+0.07 pp [+0.00, +0.15]; new H=0 | 0.46% (20; H=0)<br>+0.07 pp [-0.07, +0.22]; new H=0 | 4.80% (210; H=1)<br>+4.07 pp [+0.40, +11.79] \*; new H=1 |
| Resample-only control | 0.27% (12; H=0)<br>+0.00 pp [+0.00, +0.00]; new H=0 | 0.27% (12; H=0)<br>+0.00 pp [+0.00, +0.00]; new H=0 | 0.39% (17; H=0)<br>+0.00 pp [+0.00, +0.00]; new H=0 | 0.75% (33; H=0)<br>+0.02 pp [-0.07, +0.12]; new H=0 |
| ClearSpeechNet (ours) | 0.30% (13; H=0)<br>+0.02 pp [+0.00, +0.08]; new H=0 | 0.30% (13; H=0)<br>+0.02 pp [+0.00, +0.07]; new H=0 | 0.34% (15; H=0)<br>-0.05 pp [-0.12, +0.00]; new H=0 | 1.19% (52; H=0)<br>+0.46 pp [+0.21, +0.72] \*\*; new H=0 |
| ClearSpeechNet-ASR (ours, v2) | 0.27% (12; H=0)<br>+0.00 pp [+0.00, +0.00]; new H=0 | 0.27% (12; H=0)<br>+0.00 pp [+0.00, +0.00]; new H=0 | 0.37% (16; H=0)<br>-0.02 pp [-0.07, +0.00]; new H=0 | 1.01% (44; H=0)<br>+0.27 pp [+0.02, +0.54] \*; new H=0 |
| ClearSpeechNet v3 (ours, 50 h) | 0.27% (12; H=0)<br>+0.00 pp [+0.00, +0.00]; new H=0 | 0.27% (12; H=0)<br>+0.00 pp [+0.00, +0.00]; new H=0 | 0.39% (17; H=0)<br>+0.00 pp [+0.00, +0.00]; new H=0 | 0.71% (31; H=0)<br>-0.02 pp [-0.17, +0.10]; new H=0 |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 0.27% (12; H=0)<br>+0.00 pp [+0.00, +0.00]; new H=0 | 0.27% (12; H=0)<br>+0.00 pp [+0.00, +0.00]; new H=0 | 0.37% (16; H=0)<br>-0.02 pp [-0.07, +0.00]; new H=0 | 0.66% (29; H=0)<br>-0.07 pp [-0.22, +0.05]; new H=0 |

Cells: insertion rate = insertions / reference words (total insertions; H = utterances flagged as hallucinated: an n-gram (n <= 4) repeated >= 4 times in a row, or >= 10 insertions and >= 50% of the reference length). For enhancers: change in insertion rate vs. no enhancement in percentage points (+ = more insertions) with paired-bootstrap 95% CI; \* = CI excludes 0; \*\* = Holm-significant; new H = utterances hallucinated with the enhancer but not without it.

### Sensitivity: without hallucinated utterances

Excluded 1 (utterance, condition) pairs flagged as hallucinated under any method (per condition: {'snr0': 1}); the same pairs are dropped for every method so the comparison stays paired. IDs in `en_test_sensitivity_excluded.csv`. The main table above (all utterances) is primary.

| Method | Clean | 20 dB | 10 dB | 0 dB |
|---|---|---|---|---|
| No enhancement | 3.4 / 1.3 | 3.4 / 1.3 | 4.3 / 1.7 | 8.8 / 4.6 |
| Spectral gating | 3.5 / 1.4<br>-5.4% [-13, -1] \* | 3.5 / 1.3<br>-4.7% [-11, +1] | 4.6 / 1.9<br>-5.8% [-13, -0] \* | 9.1 / 4.7<br>-3.4% [-10, +3] |
| DeepFilterNet2 | 3.3 / 1.3<br>+0.7% [-5, +5] | 4.1 / 1.6<br>-20.3% [-35, -8] \*\* | 5.4 / 2.5<br>-24.9% [-39, -12] \*\* | 14.0 / 8.2<br>-60.1% [-82, -42] \*\* |
| Resample-only control | 3.4 / 1.3<br>-0.7% [-3, +2] | 3.4 / 1.3<br>-2.0% [-7, +1] | 4.4 / 1.8<br>-2.1% [-5, +0] | 9.1 / 4.8<br>-4.2% [-10, +0] |
| ClearSpeechNet (ours) | 3.4 / 1.3<br>-0.7% [-7, +4] | 3.6 / 1.4<br>-7.4% [-15, -1] \* | 4.4 / 1.8<br>-2.1% [-8, +5] | 9.9 / 5.3<br>-12.5% [-22, -4] \*\* |
| ClearSpeechNet-ASR (ours, v2) | 3.3 / 1.3<br>+0.7% [-2, +4] | 3.5 / 1.3<br>-3.4% [-9, +1] | 4.3 / 1.8<br>+0.0% [-4, +4] | 9.3 / 4.9<br>-6.3% [-13, -0] \* |
| ClearSpeechNet v3 (ours, 50 h) | 3.4 / 1.3<br>+0.0% [+0, +0] | 3.4 / 1.3<br>-2.0% [-7, +1] | 4.4 / 1.8<br>-1.6% [-6, +2] | 8.7 / 4.5<br>+1.0% [-2, +5] |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 3.4 / 1.3<br>+0.0% [+0, +0] | 3.4 / 1.3<br>-0.7% [-4, +2] | 4.3 / 1.8<br>+0.0% [-4, +4] | 8.7 / 4.5<br>+0.5% [-3, +4] |

Cells: WER / CER (%); for enhancers, relative WER change vs. no enhancement (+ = fewer errors) with its paired-bootstrap 95% CI. \* = CI excludes 0; \*\* = also significant after Holm correction over all comparisons of this language and split.

### Proposal target (>= 10% relative WER reduction, mean of 10 dB and 0 dB)

| method | rel_wer_reduction_snr10 | rel_wer_reduction_snr0 | average | meets_10pct_target |
|---|---|---|---|---|
| ClearSpeechNet (ours) | -2.12% | -12.40% | -7.26% | False |
| ClearSpeechNet-ASR (ours, v2) | 0.00% | -6.20% | -3.10% | False |
| ClearSpeechNet v3 (ours, 50 h) | -1.59% | 1.03% | -0.28% | False |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 0.00% | 0.52% | 0.26% | False |
| DeepFilterNet2 | -24.87% | -98.71% | -61.79% | False |
| Resample-only control | -2.12% | -4.13% | -3.13% | False |
| Spectral gating | -5.82% | -3.88% | -4.85% | False |

### By noise category

| condition | noise_category | method | n_utterances | wer | cer |
|---|---|---|---|---|---|
| snr20 | background | ClearSpeechNet (ours) | 100 | 3.26% | 1.43% |
| snr20 | background | ClearSpeechNet-ASR (ours, v2) | 100 | 3.16% | 1.41% |
| snr20 | background | ClearSpeechNet v3 (ours, 50 h) | 100 | 3.21% | 1.45% |
| snr20 | background | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 3.11% | 1.40% |
| snr20 | background | DeepFilterNet2 | 100 | 3.80% | 1.73% |
| snr20 | background | No enhancement | 100 | 3.11% | 1.40% |
| snr20 | background | Resample-only control | 100 | 3.16% | 1.41% |
| snr20 | background | Spectral gating | 100 | 3.26% | 1.41% |
| snr20 | other_noise | ClearSpeechNet (ours) | 100 | 3.96% | 1.35% |
| snr20 | other_noise | ClearSpeechNet-ASR (ours, v2) | 100 | 3.79% | 1.28% |
| snr20 | other_noise | ClearSpeechNet v3 (ours, 50 h) | 100 | 3.66% | 1.24% |
| snr20 | other_noise | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 3.66% | 1.25% |
| snr20 | other_noise | DeepFilterNet2 | 100 | 4.30% | 1.52% |
| snr20 | other_noise | No enhancement | 100 | 3.62% | 1.28% |
| snr20 | other_noise | Resample-only control | 100 | 3.70% | 1.29% |
| snr20 | other_noise | Spectral gating | 100 | 3.79% | 1.28% |
| snr10 | background | ClearSpeechNet (ours) | 100 | 3.60% | 1.59% |
| snr10 | background | ClearSpeechNet-ASR (ours, v2) | 100 | 3.75% | 1.67% |
| snr10 | background | ClearSpeechNet v3 (ours, 50 h) | 100 | 3.60% | 1.58% |
| snr10 | background | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 3.55% | 1.58% |
| snr10 | background | DeepFilterNet2 | 100 | 4.18% | 1.93% |
| snr10 | background | No enhancement | 100 | 3.65% | 1.66% |
| snr10 | background | Resample-only control | 100 | 3.70% | 1.67% |
| snr10 | background | Spectral gating | 100 | 3.84% | 1.76% |
| snr10 | other_noise | ClearSpeechNet (ours) | 100 | 5.12% | 1.97% |
| snr10 | other_noise | ClearSpeechNet-ASR (ours, v2) | 100 | 4.82% | 1.85% |
| snr10 | other_noise | ClearSpeechNet v3 (ours, 50 h) | 100 | 5.08% | 1.92% |
| snr10 | other_noise | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 4.99% | 1.91% |
| snr10 | other_noise | DeepFilterNet2 | 100 | 6.46% | 3.01% |
| snr10 | other_noise | No enhancement | 100 | 4.91% | 1.82% |
| snr10 | other_noise | Resample-only control | 100 | 5.04% | 1.95% |
| snr10 | other_noise | Spectral gating | 100 | 5.21% | 1.99% |
| snr0 | background | ClearSpeechNet (ours) | 100 | 6.18% | 3.03% |
| snr0 | background | ClearSpeechNet-ASR (ours, v2) | 100 | 6.33% | 3.10% |
| snr0 | background | ClearSpeechNet v3 (ours, 50 h) | 100 | 5.89% | 2.93% |
| snr0 | background | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 5.94% | 2.93% |
| snr0 | background | DeepFilterNet2 | 100 | 8.91% | 4.96% |
| snr0 | background | No enhancement | 100 | 6.03% | 3.01% |
| snr0 | background | Resample-only control | 100 | 6.42% | 3.29% |
| snr0 | background | Spectral gating | 100 | 6.28% | 3.01% |
| snr0 | other_noise | ClearSpeechNet (ours) | 100 | 13.26% | 7.45% |
| snr0 | other_noise | ClearSpeechNet-ASR (ours, v2) | 100 | 12.10% | 6.53% |
| snr0 | other_noise | ClearSpeechNet v3 (ours, 50 h) | 100 | 11.28% | 6.00% |
| snr0 | other_noise | ClearSpeechNet v4 (ours, 50 h, ASR-aware) | 100 | 11.32% | 6.02% |
| snr0 | other_noise | DeepFilterNet2 | 100 | 25.23% | 16.99% |
| snr0 | other_noise | No enhancement | 100 | 11.32% | 6.04% |
| snr0 | other_noise | Resample-only control | 100 | 11.67% | 6.24% |
| snr0 | other_noise | Spectral gating | 100 | 11.75% | 6.37% |

## Dev vs. test transfer - Arabic

Relative WER change vs. no enhancement on dev and test with paired-bootstrap 95% CIs. A transfer problem is claimed only when the two intervals do not overlap: 2 of 28 method x condition cells.

| Method | Condition | Dev: rel. change [95% CI] | Test: rel. change [95% CI] | Overlap |
|---|---|---|---|---|
| Spectral gating | clean | -8.8% [-25, +0] | +2.0% [-1, +5] | yes |
| Spectral gating | snr20 | -2.2% [-5, +0] | -3.4% [-12, +2] | yes |
| Spectral gating | snr10 | -0.7% [-3, +1] | +0.3% [-2, +3] | yes |
| Spectral gating | snr0 | -0.6% [-6, +5] | +1.6% [-2, +5] | yes |
| DeepFilterNet2 | clean | -4.8% [-8, -2] | -0.1% [-3, +3] | yes |
| DeepFilterNet2 | snr20 | -10.3% [-15, -6] | -3.6% [-9, +1] | yes |
| DeepFilterNet2 | snr10 | -14.0% [-19, -10] | -8.7% [-13, -4] | yes |
| DeepFilterNet2 | snr0 | -40.8% [-57, -25] | -48.8% [-70, -29] | yes |
| Resample-only control | clean | -0.7% [-2, +0] | +2.3% [+0, +5] | yes |
| Resample-only control | snr20 | -0.5% [-2, +1] | +0.3% [-1, +2] | yes |
| Resample-only control | snr10 | -0.1% [-2, +2] | +1.3% [-1, +3] | yes |
| Resample-only control | snr0 | -4.2% [-11, +0] | +1.0% [-1, +3] | yes |
| ClearSpeechNet (ours) | clean | +0.0% [-1, +1] | +1.8% [-1, +5] | yes |
| ClearSpeechNet (ours) | snr20 | +1.2% [-0, +3] | -0.6% [-2, +1] | yes |
| ClearSpeechNet (ours) | snr10 | +0.3% [-1, +2] | -1.2% [-4, +1] | yes |
| ClearSpeechNet (ours) | snr0 | +2.6% [-0, +7] | -0.6% [-5, +3] | yes |
| ClearSpeechNet-ASR (ours, v2) | clean | -1.3% [-3, +0] | +2.9% [+0, +6] | **no - transfer problem** |
| ClearSpeechNet-ASR (ours, v2) | snr20 | +0.4% [-1, +2] | -0.8% [-3, +1] | yes |
| ClearSpeechNet-ASR (ours, v2) | snr10 | +0.2% [-1, +2] | -1.8% [-4, -0] | yes |
| ClearSpeechNet-ASR (ours, v2) | snr0 | +2.0% [-1, +7] | +0.1% [-4, +4] | yes |
| ClearSpeechNet v3 (ours, 50 h) | clean | -0.9% [-3, +1] | +3.7% [+1, +7] | **no - transfer problem** |
| ClearSpeechNet v3 (ours, 50 h) | snr20 | +0.6% [-1, +2] | -2.7% [-11, +3] | yes |
| ClearSpeechNet v3 (ours, 50 h) | snr10 | -0.2% [-2, +1] | +1.3% [-0, +3] | yes |
| ClearSpeechNet v3 (ours, 50 h) | snr0 | +0.2% [-1, +1] | +2.4% [-0, +6] | yes |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | clean | -1.2% [-3, +0] | +1.3% [-0, +3] | yes |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | snr20 | +0.9% [-0, +2] | -3.8% [-13, +1] | yes |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | snr10 | +0.2% [-1, +1] | +0.0% [-2, +1] | yes |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | snr0 | +0.1% [-1, +1] | +0.9% [-3, +5] | yes |

## Dev vs. test transfer - English

Relative WER change vs. no enhancement on dev and test with paired-bootstrap 95% CIs. A transfer problem is claimed only when the two intervals do not overlap: 2 of 28 method x condition cells.

| Method | Condition | Dev: rel. change [95% CI] | Test: rel. change [95% CI] | Overlap |
|---|---|---|---|---|
| Spectral gating | clean | -43.4% [-150, +4] | -5.4% [-13, -1] | yes |
| Spectral gating | snr20 | -3.0% [-8, +2] | -4.7% [-11, +1] | yes |
| Spectral gating | snr10 | +3.2% [-3, +10] | -5.8% [-13, -0] | yes |
| Spectral gating | snr0 | +0.6% [-3, +4] | -3.9% [-11, +2] | yes |
| DeepFilterNet2 | clean | -23.3% [-66, -1] | +0.7% [-5, +5] | yes |
| DeepFilterNet2 | snr20 | -10.2% [-20, -2] | -20.3% [-35, -8] | yes |
| DeepFilterNet2 | snr10 | -29.2% [-48, -15] | -24.9% [-39, -12] | yes |
| DeepFilterNet2 | snr0 | -43.3% [-57, -31] | -98.7% [-202, -45] | yes |
| Resample-only control | clean | -4.4% [-11, -1] | -0.7% [-3, +2] | yes |
| Resample-only control | snr20 | -1.2% [-5, +2] | -2.0% [-7, +1] | yes |
| Resample-only control | snr10 | -2.7% [-6, +0] | -2.1% [-5, +0] | yes |
| Resample-only control | snr0 | -1.1% [-4, +2] | -4.1% [-10, +1] | yes |
| ClearSpeechNet (ours) | clean | -41.5% [-141, +4] | -0.7% [-7, +4] | yes |
| ClearSpeechNet (ours) | snr20 | -10.2% [-19, -4] | -7.4% [-15, -1] | yes |
| ClearSpeechNet (ours) | snr10 | -2.3% [-10, +5] | -2.1% [-8, +5] | yes |
| ClearSpeechNet (ours) | snr0 | +2.9% [-4, +10] | -12.4% [-21, -4] | **no - transfer problem** |
| ClearSpeechNet-ASR (ours, v2) | clean | -0.6% [-3, +2] | +0.7% [-2, +4] | yes |
| ClearSpeechNet-ASR (ours, v2) | snr20 | -7.2% [-14, -2] | -3.4% [-9, +1] | yes |
| ClearSpeechNet-ASR (ours, v2) | snr10 | -1.8% [-8, +3] | +0.0% [-4, +4] | yes |
| ClearSpeechNet-ASR (ours, v2) | snr0 | +4.6% [+0, +9] | -6.2% [-12, +0] | **no - transfer problem** |
| ClearSpeechNet v3 (ours, 50 h) | clean | -0.6% [-2, +0] | +0.0% [+0, +0] | yes |
| ClearSpeechNet v3 (ours, 50 h) | snr20 | -3.0% [-7, +1] | -2.0% [-7, +1] | yes |
| ClearSpeechNet v3 (ours, 50 h) | snr10 | +0.0% [-5, +4] | -1.6% [-6, +2] | yes |
| ClearSpeechNet v3 (ours, 50 h) | snr0 | +3.2% [+1, +6] | +1.0% [-3, +5] | yes |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | clean | +0.0% [+0, +0] | +0.0% [+0, +0] | yes |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | snr20 | -2.4% [-6, +1] | -0.7% [-4, +2] | yes |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | snr10 | +1.8% [-2, +6] | +0.0% [-4, +4] | yes |
| ClearSpeechNet v4 (ours, 50 h, ASR-aware) | snr0 | +4.3% [+1, +7] | +0.5% [-3, +5] | yes |
