"""Build seeded pilot speech manifests (dev + test) for each language and audit separation.

Outputs (per language):
    data/manifests/speech_<lang>_dev.csv, speech_<lang>_test.csv
    data/manifests/speech_<lang>_audit.json   (versions, licenses, counts, overlap audit)

Usage:  python scripts/build_manifests.py --languages en ar
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.audio_io import audio_info, load_audio  # noqa: E402
from src.config import lang_cfg, load_config, manifest_path  # noqa: E402
from src.dataset import (audit_separation, load_common_voice, load_fleurs, load_librispeech,  # noqa: E402
                         select_balanced, write_manifest)

DATASET_INFO = {
    "librispeech": {"name": "LibriSpeech ASR corpus", "version": "OpenSLR SLR12", "license": "CC BY 4.0",
                    "url": "https://www.openslr.org/12/"},
    "fleurs": {"name": "FLEURS (ar_eg)", "version": "google/fleurs@70bb2e84b976b7e960aa89f1c648e09c59f894dd",
               "license": "CC BY 4.0", "url": "https://huggingface.co/datasets/google/fleurs",
               "note": "Arabic pilot stand-in; Common Voice Arabic 27.0 not available locally"},
    "common_voice": {"name": "Mozilla Common Voice (Arabic)", "version": "see source_root (e.g. 27.0)",
                     "license": "CC0-1.0", "url": "https://datacollective.mozillafoundation.org/"},
}


def load_part(cfg: dict, language: str, part: str):
    lc = lang_cfg(cfg, language)
    split = lc[f"{part}_split"]
    ds = lc["dataset"]
    if ds == "librispeech":
        return load_librispeech(lc["source_root"], split)
    if ds == "fleurs":
        return load_fleurs(lc["source_root"], split, language=language)
    if ds == "common_voice":
        root = lc.get("common_voice_root")
        if not root:
            raise ValueError("languages.ar.common_voice_root must be set for dataset=common_voice")
        return load_common_voice(root, split, language=language,
                                 audio_dir=Path(lc["source_root"]) / split)
    raise ValueError(f"Unknown dataset {ds}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/clearspeech.yaml")
    p.add_argument("--languages", nargs="+", default=["en", "ar"])
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args(argv)
    cfg = load_config(a.config, a.set)

    for language in a.languages:
        lc = lang_cfg(cfg, language)
        parts = {}
        for part in ("dev", "test"):
            pool = load_part(cfg, language, part)
            chosen = select_balanced(pool, lc["pilot_utterances_per_part"], lc["max_utterances_per_speaker"],
                                     cfg["seed"], max_duration_s=30.0)
            enriched = []
            for u in chosen:
                info = audio_info(u.audio_path)
                rms = float(np.sqrt(np.mean(load_audio(u.audio_path) ** 2)))
                if rms < 1e-4:  # guard against broken extraction / empty recordings
                    raise RuntimeError(f"{u.audio_path} is (near-)silent (RMS={rms:.2e}); check data preparation")
                enriched.append(replace(u, duration_s=round(info["duration_s"], 4), sample_rate=info["sample_rate"],
                                        language=language))
            write_manifest(enriched, manifest_path(cfg, language, part))
            parts[part] = enriched
            print(f"[{language}/{part}] pool {len(pool)} -> selected {len(enriched)} "
                  f"({sum(u.duration_s for u in enriched) / 60:.1f} min)")
        audit = audit_separation(parts["dev"], parts["test"])
        meta = {
            "language": language, "dataset": DATASET_INFO[lc["dataset"]], "seed": cfg["seed"],
            "splits": {part: lc[f"{part}_split"] for part in ("dev", "test")},
            "selection": {"utterances_per_part": lc["pilot_utterances_per_part"],
                          "max_utterances_per_speaker": lc["max_utterances_per_speaker"],
                          "max_duration_s": 30.0, "method": "seeded speaker-balanced round robin"},
            "durations_min": {k: round(sum(u.duration_s for u in v) / 60, 3) for k, v in parts.items()},
            "sample_rates": sorted({u.sample_rate for v in parts.values() for u in v}),
            "separation_audit": audit,
        }
        out = manifest_path(cfg, language, "dev").parent / f"speech_{language}_audit.json"
        out.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[{language}] separation audit passed: {audit['passed']} "
              f"(speaker ids available: {audit['speaker_ids_available']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
