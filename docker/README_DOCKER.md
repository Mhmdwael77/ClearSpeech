# ClearSpeech - Docker image (DSAI 456 final submission)

**Question:** does speech enhancement before Whisper improve transcription of noisy English and Arabic speech?

## Run

```bash
docker pull <dockerhub-user>/dsai456-2627-clearspeech:final
docker run --rm <dockerhub-user>/dsai456-2627-clearspeech:final
```

To keep the figures and CSVs:

```bash
docker run --rm -v "$(pwd)/outputs:/app/outputs" <dockerhub-user>/dsai456-2627-clearspeech:final
```

CPU only, no GPU, no internet and no training at run time. Seed 0, pinned library versions.

## What the default command does

1. Loads the saved models: Whisper Small (frozen) and our trained enhancer **ClearSpeechNet v4**
   (`models/v4/clearspeech_net_v4/best.pt`, 1.35 M parameters).
2. Evaluates them **live** on a fixed subset of the held-out **test** mixtures: the first test utterance
   per language (English: LibriSpeech test-clean; Arabic: FLEURS ar_eg test), clean / 10 dB / 0 dB MUSAN noise,
   with and without enhancement, and prints WER / CER next to the numbers recorded for the same utterances.
   This part takes about 100 s on a laptop CPU (whole run about 110 s on an Intel i7-12650H).
   `-e N_UTTS=5` or `-e N_UTTS=10` uses more of the 10 utterances bundled per language
   (about 100 s per extra utterance per language).
3. Prints the full 200-utterance-per-language test results from the report (all baselines).
4. Shows the training curves of ClearSpeechNet v4 (table + `outputs/training_curves_clearspeech_net_v4.png`).
5. Prints the error analysis: substitutions / deletions / insertions, WER by noise category,
   hallucinated insertions, and the examples where enhancement changed the result most.

The full run (200 utterances x 4 conditions x 8 systems) took hours on a GPU, so the image re-runs a subset
and reports the recorded full numbers. The recorded run used fp16 on a GPU; on CPU (fp32) a few transcripts
can differ by a word.

## Not in this image

The Arabic recognizer used in our web demo (ClearSpeech ASR, a LoRA fine-tune of Whisper Large-v3 Turbo) is not
included: its adapter may not be redistributed, and it is too slow for the 5-minute CPU limit. Every result table
in the report was measured with Whisper Small in both languages, which is what this image reproduces.
