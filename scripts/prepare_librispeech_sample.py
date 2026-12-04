"""Download a small, deterministic, multi-speaker sample of an official LibriSpeech partition.

The official OpenSLR archive is *streamed* in archive order. For each of the first
``--max-speakers`` speakers, the first ``--chapters-per-speaker`` chapters are
extracted completely; streaming stops once enough speakers are collected, so only
part of the archive is downloaded. FLAC is converted losslessly to 16-bit WAV and
``*.trans.txt`` files are copied byte-for-byte, keeping the official layout::

    <out_root>/LibriSpeech/<split>/<speaker>/<chapter>/<speaker>-<chapter>-<idx>.wav

Usage (from the project root):
    python scripts/prepare_librispeech_sample.py --split dev-clean  --max-speakers 10
    python scripts/prepare_librispeech_sample.py --split test-clean --max-speakers 10
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

import soundfile as sf

MIRRORS = (
    "https://openslr.elda.org/resources/12/{split}.tar.gz",   # EU mirror (faster here)
    "https://www.openslr.org/resources/12/{split}.tar.gz",
)
OFFICIAL_SPLITS = (
    "dev-clean", "dev-other", "test-clean", "test-other",
    "train-clean-100", "train-clean-360", "train-other-500",
)


def _safe_relative_parts(name: str, split: str) -> tuple[str, ...] | None:
    parts = PurePosixPath(name).parts
    if len(parts) < 3 or parts[0] != "LibriSpeech" or parts[1] != split:
        return None
    rel = parts[2:]
    if any(p in ("..", "") or ":" in p for p in rel):
        return None
    return rel


def _open(split: str, url: str | None):
    errors = []
    for template in ([url] if url else MIRRORS):
        u = template.format(split=split)
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "librispeech-sample-fetcher"})
            return u, urllib.request.urlopen(req, timeout=60)
        except Exception as exc:  # try next mirror
            errors.append(f"{u}: {exc}")
    raise RuntimeError("All mirrors failed:\n" + "\n".join(errors))


def prepare(split: str, max_speakers: int, chapters_per_speaker: int, out_root: Path,
            url: str | None = None, max_utts_per_chapter: int | None = None) -> Path:
    split_dir = out_root / "LibriSpeech" / split
    split_dir.mkdir(parents=True, exist_ok=True)
    used_url, resp = _open(split, url)
    print(f"Streaming {used_url}")

    chapters: dict[str, list[str]] = {}
    current: tuple[str, str] | None = None
    n_audio = 0
    with resp, tarfile.open(fileobj=resp, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            rel = _safe_relative_parts(member.name, split)
            if rel is None or len(rel) != 3:
                continue
            speaker, chapter, fname = rel
            if (speaker, chapter) != current:
                current = (speaker, chapter)
                if speaker not in chapters:
                    if len(chapters) >= max_speakers:
                        break  # archive grouped by speaker/chapter -> earlier ones complete
                    chapters[speaker] = []
                if chapter not in chapters[speaker]:
                    chapters[speaker].append(chapter)
            if chapters[speaker].index(chapter) >= chapters_per_speaker:
                continue
            fobj = tar.extractfile(member)
            if fobj is None:
                continue
            data = fobj.read()
            chapter_dir = split_dir / speaker / chapter
            chapter_dir.mkdir(parents=True, exist_ok=True)
            if fname.endswith(".trans.txt"):
                (chapter_dir / fname).write_bytes(data)  # full transcript; loader skips lines without audio
            elif fname.endswith(".flac"):
                idx = int(fname[:-5].rsplit("-", 1)[-1])
                if max_utts_per_chapter is not None and idx >= max_utts_per_chapter:
                    continue
                audio, sr = sf.read(io.BytesIO(data), dtype="int16")
                sf.write(chapter_dir / (fname[:-5] + ".wav"), audio, sr, subtype="PCM_16")
                n_audio += 1

    kept = {s: c[:chapters_per_speaker] for s, c in chapters.items()}
    print(f"Done: {n_audio} new utterances; speakers/chapters: {kept}")
    (split_dir / "SOURCE.json").write_text(json.dumps({
        "corpus": "LibriSpeech ASR corpus (OpenSLR SLR12)", "license": "CC BY 4.0",
        "url": used_url, "split": split, "selection": "first speakers in archive order",
        "max_speakers": max_speakers, "chapters_per_speaker": chapters_per_speaker,
        "max_utts_per_chapter": max_utts_per_chapter,
        "speakers_chapters": kept,
    }, indent=2), encoding="utf-8")
    return split_dir


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="dev-clean", choices=OFFICIAL_SPLITS)
    p.add_argument("--max-speakers", type=int, default=10)
    p.add_argument("--chapters-per-speaker", type=int, default=1)
    p.add_argument("--out-root", type=Path, default=Path("data/samples"))
    p.add_argument("--max-utts-per-chapter", type=int, default=None,
                   help="Keep only utterances with index < N in each chapter (limits disk use).")
    p.add_argument("--url", default=None, help="Override archive URL template ({split} placeholder).")
    args = p.parse_args(argv)
    if args.max_speakers < 1 or args.chapters_per_speaker < 1:
        p.error("--max-speakers and --chapters-per-speaker must be >= 1")
    prepare(args.split, args.max_speakers, args.chapters_per_speaker, args.out_root, args.url,
            args.max_utts_per_chapter)
    return 0


if __name__ == "__main__":
    sys.exit(main())
