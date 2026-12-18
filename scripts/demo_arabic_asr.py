"""ClearSpeech-ASR demo (Egyptian Arabic): Whisper Large-v3 Turbo + our LoRA adapter, CPU.

Not part of the default evaluation (which uses Whisper Small, as in every result table).

    docker run --rm IMAGE python scripts/demo_arabic_asr.py               
    docker run --rm -v "%cd%/clips:/clips" IMAGE python scripts/demo_arabic_asr.py /clips/a.wav /clips/b.mp3

Add --enhance to run ClearSpeechNet v4 first (the app's full Arabic pipeline).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import logging

logging.disable(logging.WARNING)

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.audio_io import load_audio
from src.clearspeech_asr import ClearSpeechASRTranscriber
from src.evaluation import score_utterance
from src.text_normalization import get_normalizer


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="*", help="audio files (default: bundled Arabic test clips)")
    p.add_argument("--enhance", action="store_true", help="run ClearSpeechNet v4 before recognition")
    a = p.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(4)

    print("Loading ClearSpeech-ASR (Whisper Large-v3 Turbo + Egyptian Arabic LoRA) on CPU ...", flush=True)
    t0 = time.perf_counter()
    asr = ClearSpeechASRTranscriber(device="cpu", warmup=False)
    print(f"  loaded in {time.perf_counter() - t0:.0f} s")
    enh = None
    if a.enhance:
        from src.enhancement.clearspeech_net import ClearSpeechNetEnhancer

        floor = json.loads((ROOT / "configs/tuned/v2/clearspeech_net_v4.json").read_text(encoding="utf-8"))
        enh = ClearSpeechNetEnhancer(checkpoint=ROOT / "models/v4/clearspeech_net_v4/best.pt", device="cpu",
                                     mask_floor=floor["languages"]["ar"]["best_params"]["mask_floor"],
                                     name="clearspeech_net_v4")
        print("  ClearSpeechNet v4 enhancer on")

    norm = get_normalizer("ar", {"remove_diacritics": True, "remove_tatweel": True,
                                 "arabic_indic_digits_to_ascii": True, "remove_punctuation": True})
    if a.files:
        items = [dict(audio=f, reference="", whisper_small="") for f in a.files]
    else:
        s = pd.read_csv(ROOT / "docker/data/subset_test.csv", keep_default_na=False)
        s = s[(s.language == "ar") & (s.method == "none")]
        first = list(dict.fromkeys(s.utterance_id))[:1]
        s = s[s.utterance_id.isin(first)]
        items = [dict(audio=str(ROOT / "docker" / r.audio), reference=r.reference_text,
                      whisper_small=r.recorded_prediction, condition=r.condition) for r in s.itertuples()]

    for it in items:
        audio = load_audio(it["audio"], 16000)
        if enh is not None:
            audio = enh.enhance(audio)
        res = asr.transcribe_array(audio, audio_path=it["audio"], language="ar")
        print("\n" + "-" * 70)
        print(f"{Path(it['audio']).name}  ({it.get('condition', '')}, {len(audio) / 16000:.1f} s audio, "
              f"{res.inference_time_s:.1f} s on CPU)")
        if res.error:
            print("  ERROR:", res.error)
            continue
        print("  ClearSpeech-ASR :", res.text)
        if it["reference"]:
            ref, hyp = norm(it["reference"]), norm(res.text)
            print("  Reference       :", ref)
            print("  Whisper Small   :", it["whisper_small"])
            ws = score_utterance(ref, it["whisper_small"]).wer
            print(f"  WER  Whisper Small {100 * ws:.1f}%  |  ClearSpeech-ASR {100 * score_utterance(ref, hyp).wer:.1f}%")
    print("\nNote: FLEURS is read Modern Standard Arabic; ClearSpeech-ASR was trained for Egyptian dialect speech.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
