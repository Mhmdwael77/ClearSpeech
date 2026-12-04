"""Prepare training data for ClearSpeechNet (our enhancement model) with a leakage audit.

Speech  : LibriSpeech train-clean-100 subset (EN) + FLEURS ar_eg train pool (AR)
          (download first: prepare_librispeech_sample.py --split train-clean-100 ... --out-root data/train,
           prepare_arabic.py --splits train --out-root data/train/fleurs_ar_eg)
Noise   : MUSAN noise files that are NOT in the dev/test noise manifest.
Val     : held out from the TRAINING pool (EN: whole speakers, AR: whole sentences, noise: whole files).
          Dev/test data is never used for training or model selection by loss.

Writes data/manifests/train_speech_{train,val}.csv, noise_train.csv and train_audit.json.
The script fails if any speaker / sentence / noise file overlaps with dev or test.

Usage:  python scripts/prepare_training_data.py --noise --manifests
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audio_io import audio_info  # noqa: E402
from src.config import load_config, manifest_path, noise_manifest_path  # noqa: E402
from src.dataset import load_fleurs, load_librispeech, read_fleurs_tsv, read_manifest, write_manifest  # noqa: E402
from src.noise import NoiseFile, inventory_hf, read_noise_manifest, write_noise_manifest  # noqa: E402


def prepare_noise(cfg: dict) -> None:
    tc, nc = cfg["training"], cfg["noise"]
    held_out = {n.rel_path for n in read_noise_manifest(noise_manifest_path(cfg))}  # dev + test files
    inv = [n for n in inventory_hf(nc["musan_hf_repo"], nc["musan_hf_revision"])
           if n.rel_path not in held_out and n.category in nc["categories"]
           and tc["noise_min_s"] <= n.duration_s <= tc["noise_max_s"]]
    rng = random.Random(cfg["seed"])
    chosen = []
    for cat, cap in tc["noise_files_per_category"].items():
        cands = sorted((n for n in inv if n.category == cat), key=lambda n: n.rel_path)
        rng.shuffle(cands)
        chosen += cands[:cap]
    out_dir = Path(cfg["paths"]["data_root"]) / "noise" / "musan"
    final = []
    from huggingface_hub import hf_hub_download
    for i, n in enumerate(sorted(chosen, key=lambda n: n.rel_path)):
        dst = out_dir / n.rel_path
        if not dst.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(hf_hub_download(nc["musan_hf_repo"], n.rel_path, repo_type="dataset",
                                            revision=nc["musan_hf_revision"]), dst)
        info = audio_info(dst)
        final.append(NoiseFile(**{**asdict(n), "part": "train", "path": dst.as_posix(),
                                  "duration_s": info["duration_s"], "sample_rate": info["sample_rate"]}))
        if (i + 1) % 25 == 0:
            print(f"  noise {i + 1}/{len(chosen)}")
    # file-level train/val split of training noise
    rng.shuffle(final)
    n_val = max(2, int(len(final) * tc["val_fraction"]))
    final = [replace(n, part="train_val") if i < n_val else n for i, n in enumerate(final)]
    write_noise_manifest(sorted(final, key=lambda n: (n.part, n.rel_path)),
                         Path(cfg["paths"]["manifests"]) / "noise_train.csv")
    print(f"Training noise: {len(final)} files ({n_val} validation) "
          f"{ {c: sum(n.category == c for n in final) for c in tc['noise_files_per_category']} }")


def build_manifests(cfg: dict) -> dict:
    tc = cfg["training"]
    rng = random.Random(cfg["seed"])
    en = load_librispeech(tc["en_root"], "train-clean-100")
    ar = load_fleurs(tc["ar_root"], "train", language="ar")
    # EN validation = whole held-out speakers
    spk = sorted({u.speaker_id for u in en})
    rng.shuffle(spk)
    val_spk = set(spk[:max(2, int(len(spk) * tc["val_fraction"]))])
    # AR validation = whole held-out sentences (FLEURS has no speaker ids)
    sent = sorted({u.chapter_id for u in ar})
    rng.shuffle(sent)
    val_sent = set(sent[:max(2, int(len(sent) * tc["val_fraction"]))])
    train = [u for u in en if u.speaker_id not in val_spk] + [u for u in ar if u.chapter_id not in val_sent]
    val = [u for u in en if u.speaker_id in val_spk] + [u for u in ar if u.chapter_id in val_sent]
    mdir = Path(cfg["paths"]["manifests"])
    write_manifest(train, mdir / "train_speech_train.csv")
    write_manifest(val, mdir / "train_speech_val.csv")

    # ------------------------------------------------------------- leakage audit vs. dev/test
    eval_en = [u for part in ("dev", "test") for u in read_manifest(manifest_path(cfg, "en", part))]
    eval_spk = {u.speaker_id for u in eval_en}
    # all speakers of the full official dev/test partitions we downloaded, not only the pilot subset
    for split in ("dev-clean", "test-clean"):
        d = Path(cfg["languages"]["en"]["source_root"]) / split
        eval_spk |= {p.name for p in d.iterdir() if p.is_dir()} if d.is_dir() else set()
    eval_sent = set()
    for split in ("dev", "test"):  # every sentence id in the official FLEURS dev/test TSVs
        tsv = Path(cfg["languages"]["ar"]["source_root"]) / f"{split}.tsv"
        eval_sent |= {r["id"] for r in read_fleurs_tsv(tsv)}
    train_noise = read_noise_manifest(mdir / "noise_train.csv")
    eval_noise = {n.rel_path for n in read_noise_manifest(noise_manifest_path(cfg))}
    audit = {
        "en_train_utterances": sum(u.language == "en" for u in train),
        "ar_train_utterances": sum(u.language == "ar" for u in train),
        "en_val_utterances": sum(u.language == "en" for u in val),
        "ar_val_utterances": sum(u.language == "ar" for u in val),
        "train_hours": round(sum(audio_info(u.audio_path)["duration_s"] for u in train) / 3600, 3),
        "en_speakers_train": len({u.speaker_id for u in en}) - len(val_spk), "en_speakers_val": len(val_spk),
        "speaker_overlap_with_eval": sorted({u.speaker_id for u in en} & eval_spk),
        "sentence_overlap_with_eval": sorted({u.chapter_id for u in ar} & eval_sent),
        "noise_overlap_with_eval": sorted({n.rel_path for n in train_noise} & eval_noise),
        "noise_files_train": sum(n.part == "train" for n in train_noise),
        "noise_files_val": sum(n.part == "train_val" for n in train_noise),
        "train_val_speaker_overlap": sorted({u.speaker_id for u in train if u.speaker_id} &
                                            {u.speaker_id for u in val if u.speaker_id}),
        "train_val_sentence_overlap": sorted({u.chapter_id for u in train if u.language == "ar"} &
                                             {u.chapter_id for u in val if u.language == "ar"}),
    }
    audit["both_languages_present"] = bool(audit["en_train_utterances"] and audit["ar_train_utterances"]
                                           and audit["en_val_utterances"] and audit["ar_val_utterances"])
    audit["passed"] = audit["both_languages_present"] and not (audit["speaker_overlap_with_eval"] or audit["sentence_overlap_with_eval"]
                           or audit["noise_overlap_with_eval"] or audit["train_val_speaker_overlap"]
                           or audit["train_val_sentence_overlap"])
    (mdir / "train_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if not isinstance(v, list) or v}, indent=2))
    if not audit["passed"]:
        raise SystemExit("Training data audit FAILED (overlap with evaluation data or a language is missing)")
    return audit


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/clearspeech.yaml")
    p.add_argument("--noise", action="store_true", help="select + download training noise")
    p.add_argument("--manifests", action="store_true", help="build train/val manifests + audit")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    if a.noise:
        prepare_noise(cfg)
    if a.manifests:
        build_manifests(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
