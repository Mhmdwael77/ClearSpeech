"""Prepare a reproducible Arabic pilot pool (FLEURS ar_eg stand-in, or Common Voice Arabic).

FLEURS (default, public, CC BY 4.0)
    Downloads ``data/ar_eg/{split}.tsv`` from the pinned HF revision of ``google/fleurs``,
    draws a seeded, sentence-balanced pool of ``--pool-size`` clips per split from the TSV,
    then streams ``audio/{split}.tar.gz`` and extracts only those clips.

Common Voice (requires a locally downloaded official release; Mozilla Data Collective
account needed - not downloadable anonymously)
    ``--source common_voice --cv-root <.../cv-corpus-27.0-.../ar>``: validated clips of the
    official dev/test TSVs, seeded speaker(client)-balanced pool, MP3 -> 16 kHz WAV.

Usage:
    python scripts/prepare_arabic.py --source fleurs --pool-size 40
    python scripts/prepare_arabic.py --source common_voice --cv-root data/raw/cv-corpus-27.0/ar
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
from pathlib import Path, PurePosixPath

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audio_io import load_audio, save_audio  # noqa: E402
from src.dataset import Utterance, load_common_voice, read_fleurs_tsv, select_balanced  # noqa: E402

FLEURS_REPO = "google/fleurs"
FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
FLEURS_LANG = "ar_eg"


def prepare_fleurs(out_root: Path, pool_size: int, seed: int, splits=("dev", "test"),
                   max_per_sentence: int = 1, selection: str = "seeded") -> None:
    """selection='seeded': seeded sentence-balanced pool drawn from the TSV (needs most of the archive).
    selection='archive_order': first ``pool_size`` eligible clips in archive order (deterministic,
    stops early - used for the large train split)."""
    from huggingface_hub import hf_hub_download, hf_hub_url
    import requests

    out_root.mkdir(parents=True, exist_ok=True)
    info = {"corpus": "FLEURS (google/fleurs)", "config": FLEURS_LANG, "license": "CC BY 4.0",
            "hf_revision": FLEURS_REVISION, "role": "Arabic pilot stand-in for Common Voice Arabic",
            "speaker_ids": "not provided by FLEURS", "splits": {}}
    for split in splits:
        tsv_local = hf_hub_download(FLEURS_REPO, f"data/{FLEURS_LANG}/{split}.tsv",
                                    repo_type="dataset", revision=FLEURS_REVISION)
        tsv_out = out_root / f"{split}.tsv"
        tsv_out.write_bytes(Path(tsv_local).read_bytes())  # preserve original metadata verbatim
        rows = read_fleurs_tsv(tsv_out)
        pseudo = [Utterance(utterance_id=Path(r["file_name"]).stem, speaker_id="",
                            audio_path=Path(r["file_name"]), reference_text=r["raw_transcription"],
                            chapter_id=r["id"], duration_s=int(r["num_samples"]) / 16000)
                  for r in rows]
        pool = select_balanced(pseudo, pool_size, max_per_group=max_per_sentence, seed=seed, max_duration_s=25.0)
        wanted = {u.audio_path.name for u in pool}
        if selection == "archive_order":
            wanted = set()  # decided while streaming
            eligible = {u.audio_path.name: u.chapter_id for u in pseudo if (u.duration_s or 0) <= 25.0}
            per_sentence: dict[str, int] = {}
        split_dir = out_root / split
        split_dir.mkdir(exist_ok=True)
        todo = {n for n in wanted if not (split_dir / n).is_file()}
        print(f"[{split}] {len(rows)} rows in TSV, pool {len(wanted) or pool_size}, to extract {len(todo) or pool_size}")
        if todo or selection == "archive_order":
            url = hf_hub_url(FLEURS_REPO, f"data/{FLEURS_LANG}/audio/{split}.tar.gz",
                             repo_type="dataset", revision=FLEURS_REVISION)
            if selection == "archive_order":  # resume: clips already on disk count towards the pool
                for f in sorted(split_dir.glob("*.wav")):
                    if f.name in eligible and per_sentence.get(eligible[f.name], 0) < max_per_sentence:
                        wanted.add(f.name)
                        per_sentence[eligible[f.name]] = per_sentence.get(eligible[f.name], 0) + 1
            for attempt in range(1, 6):  # the stream can drop on slow links: restart, skipping finished clips
                try:
                    _stream_fleurs(url, split_dir, selection, eligible if selection == "archive_order" else None,
                                   per_sentence if selection == "archive_order" else None,
                                   wanted, todo, pool_size, max_per_sentence)
                    break
                except Exception as exc:  # network errors: requests / urllib3 / tarfile read errors
                    print(f"  stream interrupted ({type(exc).__name__}); retry {attempt}/5 "
                          f"with {len(wanted) if selection == 'archive_order' else len(todo)} clips done", flush=True)
            else:
                raise RuntimeError("FLEURS download failed after 5 attempts")
        if todo:
            print(f"WARNING: {len(todo)} clips not found in archive")
        info["splits"][split] = {"tsv_rows": len(rows), "selection": selection, "pool": sorted(wanted)}
    (out_root / "SOURCE.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"FLEURS pool ready in {out_root}")


def _stream_fleurs(url, split_dir, selection, eligible, per_sentence, wanted, todo, pool_size, max_per_sentence):
    """Stream a FLEURS audio tarball and extract the selected clips (mutates wanted/todo/per_sentence)."""
    import requests

    if selection == "archive_order" and len(wanted) >= pool_size:
        return
    with requests.get(url, stream=True, timeout=(30, 120)) as resp:
        resp.raise_for_status()
        resp.raw.decode_content = False
        with tarfile.open(fileobj=resp.raw, mode="r|gz") as tar:
            for m in tar:
                name = PurePosixPath(m.name).name
                if not m.isfile():
                    continue
                if selection == "archive_order":
                    if name in wanted or name not in eligible:
                        continue
                    sid = eligible[name]
                    if per_sentence.get(sid, 0) >= max_per_sentence:
                        continue
                elif name not in todo:
                    continue
                # FLEURS WAVs are 32-bit float: read as float (reading float data as
                # int16 truncates instead of scaling), then store as 16-bit PCM.
                audio, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32")
                if not np.any(audio):
                    print(f"WARNING: {name} is all zeros in the source archive")
                sf.write(split_dir / name, audio, sr, subtype="PCM_16")
                if selection == "archive_order":
                    per_sentence[sid] = per_sentence.get(sid, 0) + 1
                    wanted.add(name)
                    if len(wanted) % 50 == 0:
                        print(f"  {len(wanted)}/{pool_size}", flush=True)
                    if len(wanted) >= pool_size:
                        return
                else:
                    todo.discard(name)
                    if not todo:
                        return


def prepare_common_voice(cv_root: Path, out_root: Path, pool_size: int, seed: int) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    info = {"corpus": "Mozilla Common Voice", "locale": "ar", "source_dir": str(cv_root),
            "license": "CC0-1.0", "selection": "validated clips of official dev/test TSVs", "splits": {}}
    for split in ("dev", "test"):
        utts = load_common_voice(cv_root, split)
        pool = select_balanced(utts, pool_size, max_per_group=1, seed=seed)
        for u in pool:
            dst = out_root / split / f"{u.utterance_id}.wav"
            if not dst.exists():
                save_audio(dst, load_audio(u.audio_path, 16000), 16000)
        for name in ("validated.tsv", f"{split}.tsv"):
            (out_root / name).write_bytes((cv_root / name).read_bytes())
        info["splits"][split] = {"validated_in_split": len(utts), "pool": [u.utterance_id for u in pool]}
        print(f"[{split}] {len(utts)} validated clips, pool {len(pool)}")
    (out_root / "SOURCE.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["fleurs", "common_voice"], default="fleurs")
    p.add_argument("--cv-root", type=Path, help="Official Common Voice locale directory (contains validated.tsv)")
    p.add_argument("--out-root", type=Path)
    p.add_argument("--pool-size", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--splits", nargs="+", default=["dev", "test"], choices=["dev", "test", "train"])
    p.add_argument("--max-per-sentence", type=int, default=1)
    p.add_argument("--selection", choices=["seeded", "archive_order"], default="seeded")
    a = p.parse_args(argv)
    if a.source == "fleurs":
        prepare_fleurs(a.out_root or Path("data/samples/fleurs_ar_eg"), a.pool_size, a.seed, a.splits,
                       a.max_per_sentence, a.selection)
    else:
        if not a.cv_root:
            p.error("--cv-root is required for common_voice")
        prepare_common_voice(a.cv_root, a.out_root or Path("data/samples/common_voice_ar"), a.pool_size, a.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
