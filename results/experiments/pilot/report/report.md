# ClearSpeech results - run `pilot`

English and Arabic are reported separately (no pooled word counts). WER/CER are corpus-level (aggregated edit counts). CIs: 95% bootstrap over utterances; comparisons use a paired bootstrap with 1000 resamples. Relative WER reduction > 0 means the method helps; < 0 means it hurts.

## Arabic - dev (fleurs, 20 utterances)

![WER vs SNR](figures/wer_vs_snr_ar_dev.png)

### Corpus WER / CER

| condition | method | n_utterances | wer | wer_ci_low | wer_ci_high | cer | substitutions | deletions | insertions | reference_words | enhancement_rtf | total_rtf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | ClearSpeechNet (ours) | 20 | 26.51% | 19.81% | 33.76% | 8.25% | 82 | 5 | 1 | 332 | 0.005 | 0.172 |
| clean | ClearSpeechNet-ASR (ours, v2) | 20 | 26.20% | 20.13% | 32.72% | 8.15% | 81 | 5 | 1 | 332 | 0.005 | 0.281 |
| clean | DeepFilterNet2 | 20 | 28.92% | 21.07% | 37.13% | 9.00% | 90 | 4 | 2 | 332 | 0.137 | 0.304 |
| clean | No enhancement | 20 | 26.20% | 20.25% | 32.67% | 7.93% | 81 | 5 | 1 | 332 | 0.000 | 0.168 |
| clean | Resample-only control | 20 | 27.11% | 21.21% | 33.33% | 8.31% | 84 | 5 | 1 | 332 | 0.000 | 0.167 |
| clean | Spectral gating | 20 | 26.51% | 20.36% | 32.49% | 8.36% | 84 | 3 | 1 | 332 | 0.007 | 0.175 |
| snr20 | ClearSpeechNet (ours) | 20 | 28.92% | 22.94% | 35.14% | 9.11% | 89 | 4 | 3 | 332 | 0.005 | 0.170 |
| snr20 | ClearSpeechNet-ASR (ours, v2) | 20 | 30.12% | 23.68% | 36.52% | 9.27% | 92 | 5 | 3 | 332 | 0.004 | 0.273 |
| snr20 | DeepFilterNet2 | 20 | 34.94% | 26.43% | 43.68% | 11.82% | 105 | 9 | 2 | 332 | 0.014 | 0.181 |
| snr20 | No enhancement | 20 | 29.52% | 23.79% | 35.44% | 9.11% | 91 | 4 | 3 | 332 | 0.000 | 0.166 |
| snr20 | Resample-only control | 20 | 30.12% | 24.10% | 35.93% | 9.32% | 92 | 5 | 3 | 332 | 0.000 | 0.167 |
| snr20 | Spectral gating | 20 | 30.12% | 24.17% | 35.75% | 9.27% | 93 | 4 | 3 | 332 | 0.007 | 0.176 |
| snr10 | ClearSpeechNet (ours) | 20 | 33.73% | 26.17% | 40.84% | 11.24% | 104 | 6 | 2 | 332 | 0.005 | 0.171 |
| snr10 | ClearSpeechNet-ASR (ours, v2) | 20 | 33.13% | 25.67% | 40.48% | 11.29% | 102 | 6 | 2 | 332 | 0.005 | 0.271 |
| snr10 | DeepFilterNet2 | 20 | 40.36% | 31.99% | 48.74% | 14.00% | 118 | 11 | 5 | 332 | 0.014 | 0.184 |
| snr10 | No enhancement | 20 | 35.24% | 26.38% | 43.68% | 12.09% | 105 | 7 | 5 | 332 | 0.000 | 0.167 |
| snr10 | Resample-only control | 20 | 34.64% | 25.98% | 42.73% | 11.66% | 102 | 8 | 5 | 332 | 0.000 | 0.167 |
| snr10 | Spectral gating | 20 | 36.14% | 28.31% | 43.84% | 12.14% | 109 | 6 | 5 | 332 | 0.007 | 0.177 |
| snr0 | ClearSpeechNet (ours) | 20 | 46.69% | 37.07% | 56.27% | 19.12% | 139 | 11 | 5 | 332 | 0.005 | 0.174 |
| snr0 | ClearSpeechNet-ASR (ours, v2) | 20 | 46.99% | 37.26% | 56.71% | 19.81% | 143 | 9 | 4 | 332 | 0.005 | 0.283 |
| snr0 | DeepFilterNet2 | 20 | 56.63% | 43.08% | 69.08% | 24.81% | 162 | 18 | 8 | 332 | 0.014 | 0.191 |
| snr0 | No enhancement | 20 | 47.29% | 37.64% | 57.05% | 20.29% | 141 | 10 | 6 | 332 | 0.000 | 0.172 |
| snr0 | Resample-only control | 20 | 47.29% | 37.73% | 56.33% | 19.97% | 142 | 10 | 5 | 332 | 0.000 | 0.172 |
| snr0 | Spectral gating | 20 | 46.39% | 36.62% | 55.90% | 19.01% | 137 | 11 | 6 | 332 | 0.008 | 0.180 |

### Enhancement vs. un-enhanced input (paired bootstrap)

| condition | method | baseline_wer | system_wer | relative_wer_reduction | relative_wer_reduction_ci_low | relative_wer_reduction_ci_high | p_system_not_better |
|---|---|---|---|---|---|---|---|
| clean | ClearSpeechNet (ours) | 26.20% | 26.51% | -1.15% | -10.31% | 8.22% | 0.626 |
| clean | ClearSpeechNet-ASR (ours, v2) | 26.20% | 26.20% | 0.00% | -6.25% | 7.06% | 0.597 |
| clean | DeepFilterNet2 | 26.20% | 28.92% | -10.34% | -26.44% | 4.18% | 0.911 |
| clean | Resample-only control | 26.20% | 27.11% | -3.45% | -7.69% | 0.00% | 1.000 |
| clean | Spectral gating | 26.20% | 26.51% | -1.15% | -11.50% | 8.34% | 0.605 |
| snr20 | ClearSpeechNet (ours) | 29.52% | 28.92% | 2.04% | -4.17% | 9.18% | 0.348 |
| snr20 | ClearSpeechNet-ASR (ours, v2) | 29.52% | 30.12% | -2.04% | -8.91% | 4.30% | 0.771 |
| snr20 | DeepFilterNet2 | 29.52% | 34.94% | -18.37% | -35.65% | -0.92% | 0.987 |
| snr20 | Resample-only control | 29.52% | 30.12% | -2.04% | -8.79% | 4.04% | 0.800 |
| snr20 | Spectral gating | 29.52% | 30.12% | -2.04% | -11.11% | 4.94% | 0.723 |
| snr10 | ClearSpeechNet (ours) | 35.24% | 33.73% | 4.27% | -3.37% | 10.89% | 0.175 |
| snr10 | ClearSpeechNet-ASR (ours, v2) | 35.24% | 33.13% | 5.98% | -1.18% | 11.11% | 0.050 |
| snr10 | DeepFilterNet2 | 35.24% | 40.36% | -14.53% | -27.16% | -4.94% | 1.000 |
| snr10 | Resample-only control | 35.24% | 34.64% | 1.71% | -3.19% | 6.60% | 0.324 |
| snr10 | Spectral gating | 35.24% | 36.14% | -2.56% | -10.42% | 3.93% | 0.803 |
| snr0 | ClearSpeechNet (ours) | 47.29% | 46.69% | 1.27% | -5.48% | 7.80% | 0.423 |
| snr0 | ClearSpeechNet-ASR (ours, v2) | 47.29% | 46.99% | 0.64% | -4.62% | 5.45% | 0.477 |
| snr0 | DeepFilterNet2 | 47.29% | 56.63% | -19.75% | -27.28% | -10.95% | 1.000 |
| snr0 | Resample-only control | 47.29% | 47.29% | 0.00% | -3.67% | 2.74% | 0.583 |
| snr0 | Spectral gating | 47.29% | 46.39% | 1.91% | -2.40% | 6.72% | 0.239 |

### Proposal target (>= 10% relative WER reduction, mean of 10 dB and 0 dB)

| method | rel_wer_reduction_snr10 | rel_wer_reduction_snr0 | average | meets_10pct_target |
|---|---|---|---|---|
| ClearSpeechNet (ours) | 4.27% | 1.27% | 2.77% | False |
| ClearSpeechNet-ASR (ours, v2) | 5.98% | 0.64% | 3.31% | False |
| DeepFilterNet2 | -14.53% | -19.75% | -17.14% | False |
| Resample-only control | 1.71% | 0.00% | 0.85% | False |
| Spectral gating | -2.56% | 1.91% | -0.33% | False |

_Target is defined on the held-out test set; this is a development-set check._

### By noise category

| condition | noise_category | method | n_utterances | wer | cer |
|---|---|---|---|---|---|
| snr20 | background | ClearSpeechNet (ours) | 10 | 29.17% | 9.95% |
| snr20 | background | ClearSpeechNet-ASR (ours, v2) | 10 | 31.55% | 10.49% |
| snr20 | background | DeepFilterNet2 | 10 | 35.12% | 11.89% |
| snr20 | background | No enhancement | 10 | 29.76% | 9.51% |
| snr20 | background | Resample-only control | 10 | 30.95% | 10.05% |
| snr20 | background | Spectral gating | 10 | 31.55% | 10.49% |
| snr20 | other_noise | ClearSpeechNet (ours) | 10 | 28.66% | 8.29% |
| snr20 | other_noise | ClearSpeechNet-ASR (ours, v2) | 10 | 28.66% | 8.08% |
| snr20 | other_noise | DeepFilterNet2 | 10 | 34.76% | 11.75% |
| snr20 | other_noise | No enhancement | 10 | 29.27% | 8.71% |
| snr20 | other_noise | Resample-only control | 10 | 29.27% | 8.60% |
| snr20 | other_noise | Spectral gating | 10 | 28.66% | 8.08% |
| snr10 | background | ClearSpeechNet (ours) | 10 | 33.33% | 12.00% |
| snr10 | background | ClearSpeechNet-ASR (ours, v2) | 10 | 32.74% | 12.22% |
| snr10 | background | DeepFilterNet2 | 10 | 41.67% | 14.92% |
| snr10 | background | No enhancement | 10 | 35.71% | 12.65% |
| snr10 | background | Resample-only control | 10 | 36.31% | 12.54% |
| snr10 | background | Spectral gating | 10 | 38.69% | 13.62% |
| snr10 | other_noise | ClearSpeechNet (ours) | 10 | 34.15% | 10.49% |
| snr10 | other_noise | ClearSpeechNet-ASR (ours, v2) | 10 | 33.54% | 10.39% |
| snr10 | other_noise | DeepFilterNet2 | 10 | 39.02% | 13.12% |
| snr10 | other_noise | No enhancement | 10 | 34.76% | 11.54% |
| snr10 | other_noise | Resample-only control | 10 | 32.93% | 10.81% |
| snr10 | other_noise | Spectral gating | 10 | 33.54% | 10.70% |
| snr0 | background | ClearSpeechNet (ours) | 10 | 47.62% | 20.43% |
| snr0 | background | ClearSpeechNet-ASR (ours, v2) | 10 | 47.62% | 19.89% |
| snr0 | background | DeepFilterNet2 | 10 | 56.55% | 23.68% |
| snr0 | background | No enhancement | 10 | 48.21% | 20.22% |
| snr0 | background | Resample-only control | 10 | 48.21% | 20.22% |
| snr0 | background | Spectral gating | 10 | 48.21% | 20.65% |
| snr0 | other_noise | ClearSpeechNet (ours) | 10 | 45.73% | 17.84% |
| snr0 | other_noise | ClearSpeechNet-ASR (ours, v2) | 10 | 46.34% | 19.73% |
| snr0 | other_noise | DeepFilterNet2 | 10 | 56.71% | 25.92% |
| snr0 | other_noise | No enhancement | 10 | 46.34% | 20.36% |
| snr0 | other_noise | Resample-only control | 10 | 46.34% | 19.73% |
| snr0 | other_noise | Spectral gating | 10 | 44.51% | 17.42% |

## Arabic - test (fleurs, 20 utterances)

![WER vs SNR](figures/wer_vs_snr_ar_test.png)

### Corpus WER / CER

| condition | method | n_utterances | wer | wer_ci_low | wer_ci_high | cer | substitutions | deletions | insertions | reference_words | enhancement_rtf | total_rtf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | ClearSpeechNet (ours) | 20 | 28.12% | 19.76% | 37.40% | 8.51% | 97 | 5 | 6 | 384 | 0.005 | 0.184 |
| clean | ClearSpeechNet-ASR (ours, v2) | 20 | 27.60% | 19.54% | 36.49% | 8.29% | 95 | 5 | 6 | 384 | 0.005 | 0.283 |
| clean | DeepFilterNet2 | 20 | 28.39% | 19.89% | 38.09% | 9.04% | 97 | 7 | 5 | 384 | 0.115 | 0.291 |
| clean | No enhancement | 20 | 27.08% | 18.86% | 35.95% | 8.55% | 94 | 5 | 5 | 384 | 0.000 | 0.176 |
| clean | Resample-only control | 20 | 27.86% | 19.35% | 36.57% | 8.95% | 97 | 5 | 5 | 384 | 0.000 | 0.176 |
| clean | Spectral gating | 20 | 27.60% | 19.09% | 36.81% | 8.64% | 95 | 5 | 6 | 384 | 0.007 | 0.184 |
| snr20 | ClearSpeechNet (ours) | 20 | 30.99% | 23.37% | 39.47% | 9.30% | 106 | 6 | 7 | 384 | 0.005 | 0.184 |
| snr20 | ClearSpeechNet-ASR (ours, v2) | 20 | 30.47% | 21.84% | 39.75% | 9.17% | 103 | 5 | 9 | 384 | 0.005 | 0.287 |
| snr20 | DeepFilterNet2 | 20 | 32.29% | 24.03% | 41.77% | 10.32% | 108 | 10 | 6 | 384 | 0.014 | 0.189 |
| snr20 | No enhancement | 20 | 30.21% | 20.77% | 40.00% | 9.30% | 103 | 5 | 8 | 384 | 0.000 | 0.178 |
| snr20 | Resample-only control | 20 | 30.73% | 21.60% | 39.89% | 9.48% | 104 | 5 | 9 | 384 | 0.000 | 0.177 |
| snr20 | Spectral gating | 20 | 29.43% | 20.51% | 38.77% | 9.17% | 100 | 5 | 8 | 384 | 0.007 | 0.185 |
| snr10 | ClearSpeechNet (ours) | 20 | 32.55% | 23.62% | 42.66% | 10.49% | 112 | 5 | 8 | 384 | 0.005 | 0.187 |
| snr10 | ClearSpeechNet-ASR (ours, v2) | 20 | 34.38% | 25.56% | 44.68% | 10.76% | 117 | 5 | 10 | 384 | 0.005 | 0.290 |
| snr10 | DeepFilterNet2 | 20 | 37.50% | 29.63% | 46.18% | 12.87% | 126 | 10 | 8 | 384 | 0.014 | 0.194 |
| snr10 | No enhancement | 20 | 32.55% | 23.61% | 42.72% | 10.32% | 112 | 5 | 8 | 384 | 0.000 | 0.179 |
| snr10 | Resample-only control | 20 | 32.03% | 23.22% | 42.02% | 10.23% | 109 | 5 | 9 | 384 | 0.000 | 0.180 |
| snr10 | Spectral gating | 20 | 34.38% | 25.00% | 44.12% | 10.80% | 112 | 7 | 13 | 384 | 0.007 | 0.188 |
| snr0 | ClearSpeechNet (ours) | 20 | 45.05% | 36.31% | 55.22% | 19.53% | 146 | 20 | 7 | 384 | 0.005 | 0.215 |
| snr0 | ClearSpeechNet-ASR (ours, v2) | 20 | 44.53% | 34.84% | 55.21% | 19.71% | 144 | 21 | 6 | 384 | 0.004 | 0.322 |
| snr0 | DeepFilterNet2 | 20 | 62.24% | 43.19% | 85.48% | 34.57% | 178 | 19 | 42 | 384 | 0.014 | 0.219 |
| snr0 | No enhancement | 20 | 43.49% | 33.88% | 53.37% | 16.53% | 152 | 9 | 6 | 384 | 0.000 | 0.182 |
| snr0 | Resample-only control | 20 | 44.01% | 34.47% | 53.72% | 16.84% | 152 | 8 | 9 | 384 | 0.000 | 0.181 |
| snr0 | Spectral gating | 20 | 43.49% | 35.88% | 51.09% | 16.23% | 155 | 7 | 5 | 384 | 0.007 | 0.191 |

### Enhancement vs. un-enhanced input (paired bootstrap)

| condition | method | baseline_wer | system_wer | relative_wer_reduction | relative_wer_reduction_ci_low | relative_wer_reduction_ci_high | p_system_not_better |
|---|---|---|---|---|---|---|---|
| clean | ClearSpeechNet (ours) | 27.08% | 28.12% | -3.85% | -12.09% | 2.30% | 0.915 |
| clean | ClearSpeechNet-ASR (ours, v2) | 27.08% | 27.60% | -1.92% | -9.64% | 3.92% | 0.768 |
| clean | DeepFilterNet2 | 27.08% | 28.39% | -4.81% | -14.59% | 4.55% | 0.872 |
| clean | Resample-only control | 27.08% | 27.86% | -2.88% | -6.73% | 0.00% | 1.000 |
| clean | Spectral gating | 27.08% | 27.60% | -1.92% | -5.95% | 1.92% | 0.904 |
| snr20 | ClearSpeechNet (ours) | 30.21% | 30.99% | -2.59% | -14.29% | 4.11% | 0.784 |
| snr20 | ClearSpeechNet-ASR (ours, v2) | 30.21% | 30.47% | -0.86% | -8.25% | 3.88% | 0.669 |
| snr20 | DeepFilterNet2 | 30.21% | 32.29% | -6.90% | -20.59% | 2.86% | 0.919 |
| snr20 | Resample-only control | 30.21% | 30.73% | -1.72% | -8.96% | 2.94% | 0.762 |
| snr20 | Spectral gating | 30.21% | 29.43% | 2.59% | -2.11% | 6.20% | 0.140 |
| snr10 | ClearSpeechNet (ours) | 32.55% | 32.55% | 0.00% | -8.26% | 6.51% | 0.528 |
| snr10 | ClearSpeechNet-ASR (ours, v2) | 32.55% | 34.38% | -5.60% | -12.25% | -0.77% | 0.994 |
| snr10 | DeepFilterNet2 | 32.55% | 37.50% | -15.20% | -36.15% | -3.27% | 0.998 |
| snr10 | Resample-only control | 32.55% | 32.03% | 1.60% | -3.57% | 6.67% | 0.292 |
| snr10 | Spectral gating | 32.55% | 34.38% | -5.60% | -16.13% | 2.26% | 0.925 |
| snr0 | ClearSpeechNet (ours) | 43.49% | 45.05% | -3.59% | -11.67% | 2.99% | 0.888 |
| snr0 | ClearSpeechNet-ASR (ours, v2) | 43.49% | 44.53% | -2.40% | -9.15% | 2.31% | 0.817 |
| snr0 | DeepFilterNet2 | 43.49% | 62.24% | -43.11% | -86.03% | -14.37% | 1.000 |
| snr0 | Resample-only control | 43.49% | 44.01% | -1.20% | -5.48% | 2.53% | 0.762 |
| snr0 | Spectral gating | 43.49% | 43.49% | 0.00% | -10.19% | 7.41% | 0.526 |

### Proposal target (>= 10% relative WER reduction, mean of 10 dB and 0 dB)

| method | rel_wer_reduction_snr10 | rel_wer_reduction_snr0 | average | meets_10pct_target |
|---|---|---|---|---|
| ClearSpeechNet (ours) | 0.00% | -3.59% | -1.80% | False |
| ClearSpeechNet-ASR (ours, v2) | -5.60% | -2.40% | -4.00% | False |
| DeepFilterNet2 | -15.20% | -43.11% | -29.16% | False |
| Resample-only control | 1.60% | -1.20% | 0.20% | False |
| Spectral gating | -5.60% | 0.00% | -2.80% | False |

### By noise category

| condition | noise_category | method | n_utterances | wer | cer |
|---|---|---|---|---|---|
| snr20 | background | ClearSpeechNet (ours) | 10 | 22.96% | 5.97% |
| snr20 | background | ClearSpeechNet-ASR (ours, v2) | 10 | 20.92% | 5.44% |
| snr20 | background | DeepFilterNet2 | 10 | 23.47% | 6.77% |
| snr20 | background | No enhancement | 10 | 19.90% | 5.26% |
| snr20 | background | Resample-only control | 10 | 21.43% | 5.70% |
| snr20 | background | Spectral gating | 10 | 19.90% | 5.44% |
| snr20 | other_noise | ClearSpeechNet (ours) | 10 | 39.36% | 12.57% |
| snr20 | other_noise | ClearSpeechNet-ASR (ours, v2) | 10 | 40.43% | 12.83% |
| snr20 | other_noise | DeepFilterNet2 | 10 | 41.49% | 13.79% |
| snr20 | other_noise | No enhancement | 10 | 40.96% | 13.26% |
| snr20 | other_noise | Resample-only control | 10 | 40.43% | 13.18% |
| snr20 | other_noise | Spectral gating | 10 | 39.36% | 12.83% |
| snr10 | background | ClearSpeechNet (ours) | 10 | 22.96% | 6.86% |
| snr10 | background | ClearSpeechNet-ASR (ours, v2) | 10 | 24.49% | 6.95% |
| snr10 | background | DeepFilterNet2 | 10 | 29.08% | 8.65% |
| snr10 | background | No enhancement | 10 | 22.45% | 6.33% |
| snr10 | background | Resample-only control | 10 | 23.47% | 6.77% |
| snr10 | background | Spectral gating | 10 | 23.47% | 6.68% |
| snr10 | other_noise | ClearSpeechNet (ours) | 10 | 42.55% | 14.05% |
| snr10 | other_noise | ClearSpeechNet-ASR (ours, v2) | 10 | 44.68% | 14.49% |
| snr10 | other_noise | DeepFilterNet2 | 10 | 46.28% | 17.02% |
| snr10 | other_noise | No enhancement | 10 | 43.09% | 14.22% |
| snr10 | other_noise | Resample-only control | 10 | 40.96% | 13.61% |
| snr10 | other_noise | Spectral gating | 10 | 45.74% | 14.83% |
| snr0 | background | ClearSpeechNet (ours) | 10 | 39.80% | 19.61% |
| snr0 | background | ClearSpeechNet-ASR (ours, v2) | 10 | 38.27% | 19.52% |
| snr0 | background | DeepFilterNet2 | 10 | 45.92% | 20.94% |
| snr0 | background | No enhancement | 10 | 36.22% | 12.48% |
| snr0 | background | Resample-only control | 10 | 37.24% | 12.83% |
| snr0 | background | Spectral gating | 10 | 35.71% | 12.21% |
| snr0 | other_noise | ClearSpeechNet (ours) | 10 | 50.53% | 19.46% |
| snr0 | other_noise | ClearSpeechNet-ASR (ours, v2) | 10 | 51.06% | 19.90% |
| snr0 | other_noise | DeepFilterNet2 | 10 | 79.26% | 47.91% |
| snr0 | other_noise | No enhancement | 10 | 51.06% | 20.51% |
| snr0 | other_noise | Resample-only control | 10 | 51.06% | 20.77% |
| snr0 | other_noise | Spectral gating | 10 | 51.60% | 20.16% |

## English - dev (librispeech, 20 utterances)

![WER vs SNR](figures/wer_vs_snr_en_dev.png)

### Corpus WER / CER

| condition | method | n_utterances | wer | wer_ci_low | wer_ci_high | cer | substitutions | deletions | insertions | reference_words | enhancement_rtf | total_rtf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | ClearSpeechNet (ours) | 20 | 2.81% | 1.21% | 4.82% | 1.35% | 12 | 2 | 1 | 533 | 0.005 | 0.140 |
| clean | ClearSpeechNet-ASR (ours, v2) | 20 | 2.81% | 1.21% | 4.82% | 1.35% | 12 | 2 | 1 | 533 | 0.005 | 0.227 |
| clean | DeepFilterNet2 | 20 | 2.63% | 1.11% | 4.56% | 1.35% | 11 | 2 | 1 | 533 | 0.187 | 0.329 |
| clean | No enhancement | 20 | 2.81% | 1.21% | 4.82% | 1.35% | 12 | 2 | 1 | 533 | 0.000 | 0.135 |
| clean | Resample-only control | 20 | 2.81% | 1.21% | 4.82% | 1.35% | 12 | 2 | 1 | 533 | 0.000 | 0.141 |
| clean | Spectral gating | 20 | 3.00% | 1.24% | 5.20% | 1.56% | 13 | 2 | 1 | 533 | 0.008 | 0.145 |
| snr20 | ClearSpeechNet (ours) | 20 | 3.56% | 1.57% | 6.14% | 1.60% | 16 | 2 | 1 | 533 | 0.005 | 0.140 |
| snr20 | ClearSpeechNet-ASR (ours, v2) | 20 | 3.75% | 1.78% | 6.28% | 1.70% | 17 | 2 | 1 | 533 | 0.005 | 0.226 |
| snr20 | DeepFilterNet2 | 20 | 3.75% | 2.12% | 5.83% | 1.81% | 17 | 2 | 1 | 533 | 0.014 | 0.156 |
| snr20 | No enhancement | 20 | 3.38% | 1.54% | 5.68% | 1.52% | 15 | 2 | 1 | 533 | 0.000 | 0.137 |
| snr20 | Resample-only control | 20 | 3.19% | 1.38% | 5.52% | 1.35% | 15 | 2 | 0 | 533 | 0.000 | 0.143 |
| snr20 | Spectral gating | 20 | 3.19% | 1.38% | 5.52% | 1.35% | 15 | 2 | 0 | 533 | 0.007 | 0.146 |
| snr10 | ClearSpeechNet (ours) | 20 | 4.13% | 1.84% | 7.14% | 1.88% | 18 | 3 | 1 | 533 | 0.005 | 0.140 |
| snr10 | ClearSpeechNet-ASR (ours, v2) | 20 | 4.50% | 1.84% | 8.09% | 1.91% | 20 | 2 | 2 | 533 | 0.005 | 0.230 |
| snr10 | DeepFilterNet2 | 20 | 5.44% | 2.74% | 8.49% | 2.76% | 26 | 3 | 0 | 533 | 0.014 | 0.158 |
| snr10 | No enhancement | 20 | 4.13% | 1.84% | 7.17% | 1.77% | 18 | 3 | 1 | 533 | 0.000 | 0.137 |
| snr10 | Resample-only control | 20 | 4.13% | 1.84% | 7.14% | 1.84% | 18 | 3 | 1 | 533 | 0.000 | 0.142 |
| snr10 | Spectral gating | 20 | 4.32% | 1.85% | 7.38% | 1.84% | 19 | 3 | 1 | 533 | 0.007 | 0.146 |
| snr0 | ClearSpeechNet (ours) | 20 | 12.95% | 7.14% | 20.04% | 7.09% | 56 | 8 | 5 | 533 | 0.005 | 0.143 |
| snr0 | ClearSpeechNet-ASR (ours, v2) | 20 | 12.01% | 6.25% | 19.43% | 6.88% | 56 | 5 | 3 | 533 | 0.005 | 0.227 |
| snr0 | DeepFilterNet2 | 20 | 19.51% | 10.79% | 29.67% | 11.52% | 80 | 12 | 12 | 533 | 0.014 | 0.159 |
| snr0 | No enhancement | 20 | 12.95% | 7.01% | 20.09% | 7.27% | 60 | 4 | 5 | 533 | 0.000 | 0.140 |
| snr0 | Resample-only control | 20 | 13.13% | 6.41% | 21.40% | 7.13% | 58 | 6 | 6 | 533 | 0.000 | 0.142 |
| snr0 | Spectral gating | 20 | 12.76% | 7.02% | 19.70% | 7.55% | 60 | 4 | 4 | 533 | 0.007 | 0.150 |

### Enhancement vs. un-enhanced input (paired bootstrap)

| condition | method | baseline_wer | system_wer | relative_wer_reduction | relative_wer_reduction_ci_low | relative_wer_reduction_ci_high | p_system_not_better |
|---|---|---|---|---|---|---|---|
| clean | ClearSpeechNet (ours) | 2.81% | 2.81% | 0.00% | 0.00% | 0.00% | 1.000 |
| clean | ClearSpeechNet-ASR (ours, v2) | 2.81% | 2.81% | 0.00% | 0.00% | 0.00% | 1.000 |
| clean | DeepFilterNet2 | 2.81% | 2.63% | 6.67% | -20.00% | 28.57% | 0.395 |
| clean | Resample-only control | 2.81% | 2.81% | 0.00% | 0.00% | 0.00% | 1.000 |
| clean | Spectral gating | 2.81% | 3.00% | -6.67% | -18.20% | 0.00% | 1.000 |
| snr20 | ClearSpeechNet (ours) | 3.38% | 3.56% | -5.56% | -18.18% | 0.00% | 1.000 |
| snr20 | ClearSpeechNet-ASR (ours, v2) | 3.38% | 3.75% | -11.11% | -31.26% | 0.00% | 1.000 |
| snr20 | DeepFilterNet2 | 3.38% | 3.75% | -11.11% | -57.14% | 15.38% | 0.821 |
| snr20 | Resample-only control | 3.38% | 3.19% | 5.56% | 0.00% | 21.45% | 0.346 |
| snr20 | Spectral gating | 3.38% | 3.19% | 5.56% | 0.00% | 21.45% | 0.346 |
| snr10 | ClearSpeechNet (ours) | 4.13% | 4.13% | 0.00% | -14.29% | 10.34% | 0.631 |
| snr10 | ClearSpeechNet-ASR (ours, v2) | 4.13% | 4.50% | -9.09% | -40.74% | 22.24% | 0.781 |
| snr10 | DeepFilterNet2 | 4.13% | 5.44% | -31.82% | -120.00% | 6.45% | 0.947 |
| snr10 | Resample-only control | 4.13% | 4.13% | 0.00% | -14.29% | 10.34% | 0.631 |
| snr10 | Spectral gating | 4.13% | 4.32% | -4.55% | -14.81% | 0.00% | 1.000 |
| snr0 | ClearSpeechNet (ours) | 12.95% | 12.95% | 0.00% | -12.25% | 8.07% | 0.544 |
| snr0 | ClearSpeechNet-ASR (ours, v2) | 12.95% | 12.01% | 7.25% | -12.91% | 24.14% | 0.236 |
| snr0 | DeepFilterNet2 | 12.95% | 19.51% | -50.72% | -95.76% | -21.57% | 1.000 |
| snr0 | Resample-only control | 12.95% | 13.13% | -1.45% | -14.82% | 15.01% | 0.683 |
| snr0 | Spectral gating | 12.95% | 12.76% | 1.45% | -9.76% | 8.11% | 0.424 |

### Proposal target (>= 10% relative WER reduction, mean of 10 dB and 0 dB)

| method | rel_wer_reduction_snr10 | rel_wer_reduction_snr0 | average | meets_10pct_target |
|---|---|---|---|---|
| ClearSpeechNet (ours) | 0.00% | 0.00% | 0.00% | False |
| ClearSpeechNet-ASR (ours, v2) | -9.09% | 7.25% | -0.92% | False |
| DeepFilterNet2 | -31.82% | -50.72% | -41.27% | False |
| Resample-only control | 0.00% | -1.45% | -0.72% | False |
| Spectral gating | -4.55% | 1.45% | -1.55% | False |

_Target is defined on the held-out test set; this is a development-set check._

### By noise category

| condition | noise_category | method | n_utterances | wer | cer |
|---|---|---|---|---|---|
| snr20 | background | ClearSpeechNet (ours) | 10 | 2.95% | 1.44% |
| snr20 | background | ClearSpeechNet-ASR (ours, v2) | 10 | 3.28% | 1.63% |
| snr20 | background | DeepFilterNet2 | 10 | 2.62% | 1.51% |
| snr20 | background | No enhancement | 10 | 2.95% | 1.44% |
| snr20 | background | Resample-only control | 10 | 2.62% | 1.14% |
| snr20 | background | Spectral gating | 10 | 2.62% | 1.14% |
| snr20 | other_noise | ClearSpeechNet (ours) | 10 | 4.39% | 1.81% |
| snr20 | other_noise | ClearSpeechNet-ASR (ours, v2) | 10 | 4.39% | 1.81% |
| snr20 | other_noise | DeepFilterNet2 | 10 | 5.26% | 2.24% |
| snr20 | other_noise | No enhancement | 10 | 3.95% | 1.64% |
| snr20 | other_noise | Resample-only control | 10 | 3.95% | 1.64% |
| snr20 | other_noise | Spectral gating | 10 | 3.95% | 1.64% |
| snr10 | background | ClearSpeechNet (ours) | 10 | 2.62% | 1.20% |
| snr10 | background | ClearSpeechNet-ASR (ours, v2) | 10 | 3.28% | 1.51% |
| snr10 | background | DeepFilterNet2 | 10 | 3.61% | 1.81% |
| snr10 | background | No enhancement | 10 | 2.30% | 1.02% |
| snr10 | background | Resample-only control | 10 | 2.62% | 1.26% |
| snr10 | background | Spectral gating | 10 | 2.62% | 1.14% |
| snr10 | other_noise | ClearSpeechNet (ours) | 10 | 6.14% | 2.84% |
| snr10 | other_noise | ClearSpeechNet-ASR (ours, v2) | 10 | 6.14% | 2.50% |
| snr10 | other_noise | DeepFilterNet2 | 10 | 7.89% | 4.14% |
| snr10 | other_noise | No enhancement | 10 | 6.58% | 2.84% |
| snr10 | other_noise | Resample-only control | 10 | 6.14% | 2.67% |
| snr10 | other_noise | Spectral gating | 10 | 6.58% | 2.84% |
| snr0 | background | ClearSpeechNet (ours) | 10 | 11.80% | 6.50% |
| snr0 | background | ClearSpeechNet-ASR (ours, v2) | 10 | 12.13% | 6.98% |
| snr0 | background | DeepFilterNet2 | 10 | 16.39% | 9.87% |
| snr0 | background | No enhancement | 10 | 11.48% | 6.32% |
| snr0 | background | Resample-only control | 10 | 11.48% | 6.02% |
| snr0 | background | Spectral gating | 10 | 11.48% | 6.74% |
| snr0 | other_noise | ClearSpeechNet (ours) | 10 | 14.47% | 7.93% |
| snr0 | other_noise | ClearSpeechNet-ASR (ours, v2) | 10 | 11.84% | 6.72% |
| snr0 | other_noise | DeepFilterNet2 | 10 | 23.68% | 13.88% |
| snr0 | other_noise | No enhancement | 10 | 14.91% | 8.62% |
| snr0 | other_noise | Resample-only control | 10 | 15.35% | 8.71% |
| snr0 | other_noise | Spectral gating | 10 | 14.47% | 8.71% |

## English - test (librispeech, 20 utterances)

![WER vs SNR](figures/wer_vs_snr_en_test.png)

### Corpus WER / CER

| condition | method | n_utterances | wer | wer_ci_low | wer_ci_high | cer | substitutions | deletions | insertions | reference_words | enhancement_rtf | total_rtf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | ClearSpeechNet (ours) | 20 | 6.81% | 3.26% | 11.05% | 3.50% | 22 | 8 | 2 | 470 | 0.005 | 0.145 |
| clean | ClearSpeechNet-ASR (ours, v2) | 20 | 6.38% | 2.81% | 10.64% | 3.46% | 21 | 7 | 2 | 470 | 0.005 | 0.223 |
| clean | DeepFilterNet2 | 20 | 6.60% | 3.09% | 10.67% | 3.62% | 22 | 7 | 2 | 470 | 0.193 | 0.331 |
| clean | No enhancement | 20 | 7.23% | 3.45% | 11.69% | 3.62% | 24 | 8 | 2 | 470 | 0.000 | 0.139 |
| clean | Resample-only control | 20 | 7.02% | 3.34% | 11.53% | 3.66% | 23 | 8 | 2 | 470 | 0.001 | 0.142 |
| clean | Spectral gating | 20 | 7.45% | 4.18% | 11.49% | 3.87% | 24 | 8 | 3 | 470 | 0.007 | 0.147 |
| snr20 | ClearSpeechNet (ours) | 20 | 6.81% | 3.55% | 10.59% | 3.34% | 22 | 8 | 2 | 470 | 0.005 | 0.141 |
| snr20 | ClearSpeechNet-ASR (ours, v2) | 20 | 6.60% | 3.47% | 10.50% | 3.38% | 22 | 7 | 2 | 470 | 0.005 | 0.220 |
| snr20 | DeepFilterNet2 | 20 | 8.09% | 4.62% | 12.16% | 4.15% | 26 | 8 | 4 | 470 | 0.014 | 0.153 |
| snr20 | No enhancement | 20 | 7.02% | 3.87% | 10.78% | 3.42% | 22 | 9 | 2 | 470 | 0.000 | 0.137 |
| snr20 | Resample-only control | 20 | 7.02% | 3.85% | 10.87% | 3.46% | 23 | 8 | 2 | 470 | 0.001 | 0.143 |
| snr20 | Spectral gating | 20 | 7.23% | 4.18% | 10.87% | 3.62% | 23 | 9 | 2 | 470 | 0.007 | 0.148 |
| snr10 | ClearSpeechNet (ours) | 20 | 7.02% | 3.57% | 11.14% | 3.58% | 24 | 7 | 2 | 470 | 0.005 | 0.141 |
| snr10 | ClearSpeechNet-ASR (ours, v2) | 20 | 7.02% | 3.90% | 10.91% | 3.66% | 24 | 7 | 2 | 470 | 0.005 | 0.224 |
| snr10 | DeepFilterNet2 | 20 | 7.45% | 3.79% | 12.25% | 4.03% | 25 | 8 | 2 | 470 | 0.014 | 0.152 |
| snr10 | No enhancement | 20 | 6.81% | 3.31% | 10.91% | 3.42% | 23 | 7 | 2 | 470 | 0.000 | 0.136 |
| snr10 | Resample-only control | 20 | 6.81% | 3.31% | 10.91% | 3.42% | 23 | 7 | 2 | 470 | 0.000 | 0.138 |
| snr10 | Spectral gating | 20 | 6.60% | 3.19% | 10.51% | 3.30% | 22 | 7 | 2 | 470 | 0.007 | 0.146 |
| snr0 | ClearSpeechNet (ours) | 20 | 13.19% | 7.67% | 20.00% | 7.37% | 47 | 10 | 5 | 470 | 0.005 | 0.140 |
| snr0 | ClearSpeechNet-ASR (ours, v2) | 20 | 12.77% | 7.42% | 19.41% | 6.96% | 44 | 10 | 6 | 470 | 0.005 | 0.223 |
| snr0 | DeepFilterNet2 | 20 | 18.94% | 12.42% | 27.00% | 12.50% | 67 | 15 | 7 | 470 | 0.014 | 0.157 |
| snr0 | No enhancement | 20 | 12.34% | 7.65% | 17.44% | 7.57% | 41 | 10 | 7 | 470 | 0.000 | 0.134 |
| snr0 | Resample-only control | 20 | 12.13% | 7.64% | 17.10% | 7.65% | 41 | 12 | 4 | 470 | 0.000 | 0.138 |
| snr0 | Spectral gating | 20 | 13.62% | 8.06% | 20.81% | 7.74% | 48 | 10 | 6 | 470 | 0.008 | 0.146 |

### Enhancement vs. un-enhanced input (paired bootstrap)

| condition | method | baseline_wer | system_wer | relative_wer_reduction | relative_wer_reduction_ci_low | relative_wer_reduction_ci_high | p_system_not_better |
|---|---|---|---|---|---|---|---|
| clean | ClearSpeechNet (ours) | 7.23% | 6.81% | 5.88% | 0.00% | 13.33% | 0.119 |
| clean | ClearSpeechNet-ASR (ours, v2) | 7.23% | 6.38% | 11.76% | 0.00% | 29.17% | 0.039 |
| clean | DeepFilterNet2 | 7.23% | 6.60% | 8.82% | -8.00% | 25.00% | 0.173 |
| clean | Resample-only control | 7.23% | 7.02% | 2.94% | -10.34% | 20.00% | 0.475 |
| clean | Spectral gating | 7.23% | 7.45% | -2.94% | -33.37% | 14.89% | 0.701 |
| snr20 | ClearSpeechNet (ours) | 7.02% | 6.81% | 3.03% | 0.00% | 12.51% | 0.377 |
| snr20 | ClearSpeechNet-ASR (ours, v2) | 7.02% | 6.60% | 6.06% | -6.46% | 23.54% | 0.283 |
| snr20 | DeepFilterNet2 | 7.02% | 8.09% | -15.15% | -41.39% | 8.34% | 0.930 |
| snr20 | Resample-only control | 7.02% | 7.02% | 0.00% | -8.83% | 10.34% | 0.669 |
| snr20 | Spectral gating | 7.02% | 7.23% | -3.03% | -13.33% | 0.00% | 1.000 |
| snr10 | ClearSpeechNet (ours) | 6.81% | 7.02% | -3.13% | -14.82% | 0.00% | 1.000 |
| snr10 | ClearSpeechNet-ASR (ours, v2) | 6.81% | 7.02% | -3.13% | -23.54% | 5.41% | 0.815 |
| snr10 | DeepFilterNet2 | 6.81% | 7.45% | -9.37% | -39.41% | 11.11% | 0.847 |
| snr10 | Resample-only control | 6.81% | 6.81% | 0.00% | 0.00% | 0.00% | 1.000 |
| snr10 | Spectral gating | 6.81% | 6.60% | 3.13% | 0.00% | 7.41% | 0.351 |
| snr0 | ClearSpeechNet (ours) | 12.34% | 13.19% | -6.90% | -39.48% | 17.78% | 0.688 |
| snr0 | ClearSpeechNet-ASR (ours, v2) | 12.34% | 12.77% | -3.45% | -36.85% | 21.82% | 0.595 |
| snr0 | DeepFilterNet2 | 12.34% | 18.94% | -53.45% | -93.33% | -26.92% | 1.000 |
| snr0 | Resample-only control | 12.34% | 12.13% | 1.72% | -7.69% | 14.29% | 0.469 |
| snr0 | Spectral gating | 12.34% | 13.62% | -10.34% | -46.70% | 14.29% | 0.749 |

### Proposal target (>= 10% relative WER reduction, mean of 10 dB and 0 dB)

| method | rel_wer_reduction_snr10 | rel_wer_reduction_snr0 | average | meets_10pct_target |
|---|---|---|---|---|
| ClearSpeechNet (ours) | -3.13% | -6.90% | -5.01% | False |
| ClearSpeechNet-ASR (ours, v2) | -3.13% | -3.45% | -3.29% | False |
| DeepFilterNet2 | -9.37% | -53.45% | -31.41% | False |
| Resample-only control | 0.00% | 1.72% | 0.86% | False |
| Spectral gating | 3.13% | -10.34% | -3.61% | False |

### By noise category

| condition | noise_category | method | n_utterances | wer | cer |
|---|---|---|---|---|---|
| snr20 | background | ClearSpeechNet (ours) | 10 | 4.27% | 1.10% |
| snr20 | background | ClearSpeechNet-ASR (ours, v2) | 10 | 4.63% | 1.24% |
| snr20 | background | DeepFilterNet2 | 10 | 6.41% | 2.00% |
| snr20 | background | No enhancement | 10 | 4.63% | 1.24% |
| snr20 | background | Resample-only control | 10 | 4.27% | 1.10% |
| snr20 | background | Spectral gating | 10 | 4.63% | 1.24% |
| snr20 | other_noise | ClearSpeechNet (ours) | 10 | 10.58% | 6.55% |
| snr20 | other_noise | ClearSpeechNet-ASR (ours, v2) | 10 | 9.52% | 6.45% |
| snr20 | other_noise | DeepFilterNet2 | 10 | 10.58% | 7.25% |
| snr20 | other_noise | No enhancement | 10 | 10.58% | 6.55% |
| snr20 | other_noise | Resample-only control | 10 | 11.11% | 6.85% |
| snr20 | other_noise | Spectral gating | 10 | 11.11% | 7.05% |
| snr10 | background | ClearSpeechNet (ours) | 10 | 4.98% | 1.45% |
| snr10 | background | ClearSpeechNet-ASR (ours, v2) | 10 | 4.63% | 1.24% |
| snr10 | background | DeepFilterNet2 | 10 | 4.27% | 1.31% |
| snr10 | background | No enhancement | 10 | 4.98% | 1.45% |
| snr10 | background | Resample-only control | 10 | 4.98% | 1.45% |
| snr10 | background | Spectral gating | 10 | 4.63% | 1.24% |
| snr10 | other_noise | ClearSpeechNet (ours) | 10 | 10.05% | 6.65% |
| snr10 | other_noise | ClearSpeechNet-ASR (ours, v2) | 10 | 10.58% | 7.15% |
| snr10 | other_noise | DeepFilterNet2 | 10 | 12.17% | 7.94% |
| snr10 | other_noise | No enhancement | 10 | 9.52% | 6.26% |
| snr10 | other_noise | Resample-only control | 10 | 9.52% | 6.26% |
| snr10 | other_noise | Spectral gating | 10 | 9.52% | 6.26% |
| snr0 | background | ClearSpeechNet (ours) | 10 | 11.74% | 5.31% |
| snr0 | background | ClearSpeechNet-ASR (ours, v2) | 10 | 11.39% | 5.18% |
| snr0 | background | DeepFilterNet2 | 10 | 13.52% | 8.01% |
| snr0 | background | No enhancement | 10 | 8.54% | 4.83% |
| snr0 | background | Resample-only control | 10 | 8.90% | 5.04% |
| snr0 | background | Spectral gating | 10 | 11.74% | 5.31% |
| snr0 | other_noise | ClearSpeechNet (ours) | 10 | 15.34% | 10.33% |
| snr0 | other_noise | ClearSpeechNet-ASR (ours, v2) | 10 | 14.81% | 9.53% |
| snr0 | other_noise | DeepFilterNet2 | 10 | 26.98% | 18.97% |
| snr0 | other_noise | No enhancement | 10 | 17.99% | 11.52% |
| snr0 | other_noise | Resample-only control | 10 | 16.93% | 11.42% |
| snr0 | other_noise | Spectral gating | 10 | 16.40% | 11.22% |
