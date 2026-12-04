"""Phase 1 (v2) evaluation data: full official dev/test splits from Hugging Face parquet files.

Per-file, resumable, retrying downloads (src/download.py), pinned revisions:
    openslr/librispeech_asr  clean/validation (= dev-clean), clean/test (= test-clean)
    google/fleurs            parquet-data/ar_eg validation (= dev), test
Extraction keeps the official layouts so the existing loaders read them unchanged:
    data/eval_v2/LibriSpeech/<split>/<spk>/<chapter>/<utt>.flac + <spk>-<chapter>.trans.txt
        (FLAC bytes written as stored - no re-encoding; transcripts = the parquet 'text' column)
    data/eval_v2/fleurs_ar_eg/<split>/<file>.wav + <split>.tsv (the official FLEURS TSV, verbatim)
Selection of the 200-utterance sets happens later in scripts/build_manifests.py.

Usage:  python scripts/prepare_eval_v2.py --download --extract
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.download import disk_free_gb, hf_download, hf_file_size  # noqa: E402

LIBRI = ("openslr/librispeech_asr", "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1")
FLEURS = ("google/fleurs", "70bb2e84b976b7e960aa89f1c648e09c59f894dd")
FILES = [
    (FLEURS, "parquet-data/ar_eg/validation-00000-of-00001.parquet", "ar", "dev"),
    (FLEURS, "parquet-data/ar_eg/test-00000-of-00001.parquet", "ar", "test"),
    (LIBRI, "clean/validation/0000.parquet", "en", "dev-clean"),
    (LIBRI, "clean/test/0000.parquet", "en", "test-clean"),
]
OUT = Path(os.environ.get("CLEARSPEECH_DATA_DIR", "data")) / "eval_v2"


def download() -> dict:
    total = sum(hf_file_size(r, f, rev) for (r, rev), f, _, _ in FILES) / 1e9
    print(f"Phase 1 download: {total:.2f} GB in {len(FILES)} files; free disk {disk_free_gb():.1f} GB", flush=True)
    paths = {}
    for (repo, rev), fname, lang, split in FILES:
        p = hf_download(repo, fname, rev)
        print(f"  ok {repo}/{fname} ({p.stat().st_size / 1e6:.0f} MB)", flush=True)
        paths[(lang, split)] = p
    return paths


def extract_librispeech(parquet: Path, split: str) -> int:
    import pyarrow.parquet as pq

    table = pq.read_table(parquet)
    cols = table.column_names
    need = {"audio", "text", "speaker_id", "chapter_id", "id"}
    if not need <= set(cols):
        raise RuntimeError(f"Unexpected LibriSpeech parquet columns: {cols}")
    split_dir = OUT / "LibriSpeech" / split
    trans: dict[tuple, list] = defaultdict(list)
    n = 0
    for batch in table.to_batches(max_chunksize=200):
        for row in batch.to_pylist():
            spk, chap, uid = str(row["speaker_id"]), str(row["chapter_id"]), row["id"]
            d = split_dir / spk / chap
            d.mkdir(parents=True, exist_ok=True)
            dst = d / f"{uid}.flac"
            if not dst.exists():
                data = row["audio"]["bytes"]
                sf.info(io.BytesIO(data))  # validate: fails loudly on corrupt bytes
                dst.write_bytes(data)
            trans[(spk, chap)].append((uid, row["text"]))
            n += 1
    for (spk, chap), lines in trans.items():
        (split_dir / spk / chap / f"{spk}-{chap}.trans.txt").write_text(
            "".join(f"{u} {t}\n" for u, t in sorted(lines)), encoding="utf-8")
    return n


def extract_fleurs(parquet: Path, split: str) -> int:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    tsv = Path(hf_hub_download(FLEURS[0], f"data/ar_eg/{split}.tsv", repo_type="dataset", revision=FLEURS[1]))
    root = OUT / "fleurs_ar_eg"
    (root / split).mkdir(parents=True, exist_ok=True)
    (root / f"{split}.tsv").write_bytes(tsv.read_bytes())  # official metadata, verbatim
    table = pq.read_table(parquet)
    n = silent = 0
    for batch in table.to_batches(max_chunksize=100):
        for row in batch.to_pylist():
            name = Path(row["path"] or row["audio"]["path"]).name
            dst = root / split / name
            if not dst.exists():
                audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
                if not np.any(audio):
                    silent += 1
                sf.write(dst, audio, sr, subtype="PCM_16")
            n += 1
    if silent:
        print(f"  WARNING: {silent} all-zero clips in FLEURS {split}", flush=True)
    return n


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--download", action="store_true")
    p.add_argument("--extract", action="store_true")
    a = p.parse_args(argv)
    paths = download() if (a.download or a.extract) else {}
    if a.extract:
        info = {}
        for (lang, split), path in paths.items():
            n = extract_librispeech(path, split) if lang == "en" else extract_fleurs(path, split)
            info[f"{lang}/{split}"] = n
            print(f"  extracted {lang}/{split}: {n} utterances", flush=True)
        (OUT / "SOURCE.json").write_text(json.dumps({
            "librispeech": {"repo": LIBRI[0], "revision": LIBRI[1], "license": "CC BY 4.0"},
            "fleurs": {"repo": FLEURS[0], "revision": FLEURS[1], "license": "CC BY 4.0"},
            "utterances": info}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
