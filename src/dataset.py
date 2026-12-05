"""Unified bilingual speech-data interface.

Every corpus is read into the same :class:`Utterance` record and persisted as a
*speech manifest* CSV (one row per utterance) so later stages never depend on the
corpus-specific layout.

Supported sources
-----------------
* LibriSpeech (English) - official layout ``<root>/<split>/<spk>/<chapter>/*.trans.txt``.
* Mozilla Common Voice (Arabic) - official release layout ``<root>/{validated,dev,test}.tsv``
  + ``clips/*.mp3``. Only clips listed in ``validated.tsv`` are used; the official
  ``dev.tsv`` / ``test.tsv`` split membership is preserved.
* FLEURS (Arabic, ``ar_eg``) - pilot stand-in while Common Voice is unavailable:
  ``<root>/<split>.tsv`` + ``<root>/<split>/*.wav``. FLEURS has no speaker IDs.

Reference transcripts are stored exactly as published (no normalization).
Missing metadata stays empty; nothing is inferred or fabricated.
"""
from __future__ import annotations

import csv
import logging
import random
from collections import defaultdict
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)

LIBRISPEECH_DEV = ("dev-clean", "dev-other")
LIBRISPEECH_TEST = ("test-clean", "test-other")
LIBRISPEECH_TRAIN = ("train-clean-100", "train-clean-360", "train-other-500")
OFFICIAL_SPLITS = LIBRISPEECH_DEV + LIBRISPEECH_TEST + LIBRISPEECH_TRAIN
# Backwards-compatible aliases
DEV_SPLITS, TEST_SPLITS = LIBRISPEECH_DEV, LIBRISPEECH_TEST
AUDIO_EXTENSIONS = (".flac", ".wav")

csv.field_size_limit(10_000_000)


@dataclass(frozen=True)
class Utterance:
    utterance_id: str
    speaker_id: str            # '' when the corpus does not provide one
    audio_path: Path
    reference_text: str        # original transcript, never normalized
    language: str = "en"
    dataset: str = "librispeech"
    split: str = ""
    chapter_id: str = ""       # LibriSpeech chapter / FLEURS sentence id / '' otherwise
    duration_s: float | None = None
    sample_rate: int | None = None
    gender: str = ""


MANIFEST_FIELDS = [f.name for f in fields(Utterance)]


# ----------------------------------------------------------------------------- LibriSpeech
def _resolve_audio(chapter_dir: Path, utt_id: str, audio_ext: str) -> Path | None:
    exts = AUDIO_EXTENSIONS if audio_ext == "auto" else (audio_ext,)
    for ext in exts:
        candidate = chapter_dir / f"{utt_id}{ext}"
        if candidate.is_file():
            return candidate
    return None


def load_librispeech(
    root: str | Path,
    split: str,
    audio_ext: str = "auto",
    max_samples: int | None = None,
    selection: str = "first",
    seed: int = 0,
) -> list[Utterance]:
    """Read a LibriSpeech split (official layout), sorted by utterance ID."""
    if split not in OFFICIAL_SPLITS:
        raise ValueError(f"Unknown LibriSpeech split '{split}'. Expected one of {OFFICIAL_SPLITS}")
    if audio_ext != "auto" and audio_ext not in AUDIO_EXTENSIONS:
        raise ValueError(f"audio_ext must be 'auto' or one of {AUDIO_EXTENSIONS}")
    if selection not in ("first", "random"):
        raise ValueError("selection must be 'first' or 'random'")
    split_dir = Path(root) / split
    if not split_dir.is_dir():
        raise FileNotFoundError(
            f"LibriSpeech split directory not found: {split_dir}. "
            "Run scripts/prepare_librispeech_sample.py or see README 'Data setup'."
        )

    utterances: list[Utterance] = []
    missing = 0
    for trans_file in sorted(split_dir.glob("*/*/*.trans.txt")):
        chapter_dir = trans_file.parent
        speaker_id, chapter_id = chapter_dir.parent.name, chapter_dir.name
        with open(trans_file, encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                line = line.rstrip("\r\n")
                if not line.strip():
                    continue
                utt_id, _, text = line.partition(" ")
                if not text:
                    logger.warning("Malformed line %s:%d skipped", trans_file, line_no)
                    continue
                audio_path = _resolve_audio(chapter_dir, utt_id, audio_ext)
                if audio_path is None:
                    missing += 1
                    continue
                utterances.append(Utterance(
                    utterance_id=utt_id, speaker_id=speaker_id, audio_path=audio_path,
                    reference_text=text, language="en", dataset="librispeech",
                    split=split, chapter_id=chapter_id,
                ))
    if missing:
        logger.warning("%d transcript entries had no matching audio file and were skipped", missing)
    if not utterances:
        raise FileNotFoundError(f"No utterances with audio found under {split_dir}")

    utterances.sort(key=lambda u: u.utterance_id)
    if max_samples is not None and max_samples < len(utterances):
        if selection == "first":
            utterances = utterances[:max_samples]
        else:
            utterances = sorted(random.Random(seed).sample(utterances, max_samples),
                                key=lambda u: u.utterance_id)
    return utterances


# ----------------------------------------------------------------------------- Common Voice
def _read_tsv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))


def load_common_voice(root: str | Path, split: str, language: str = "ar",
                      audio_dir: str | Path | None = None) -> list[Utterance]:
    """Read an official Common Voice release directory for one locale.

    ``split`` is 'dev' or 'test' (official ``dev.tsv`` / ``test.tsv``). Clips are kept
    only if they also appear in ``validated.tsv``. ``audio_dir`` may point to converted
    WAVs named ``<clip stem>.wav``; default is the original ``clips/`` folder.
    """
    root = Path(root)
    if split not in ("dev", "test", "train"):
        raise ValueError("Common Voice split must be 'dev', 'test' or 'train'")
    split_tsv, validated_tsv = root / f"{split}.tsv", root / "validated.tsv"
    for p in (split_tsv, validated_tsv):
        if not p.is_file():
            raise FileNotFoundError(f"Common Voice file not found: {p}")
    validated = {r["path"] for r in _read_tsv(validated_tsv)}
    clips = Path(audio_dir) if audio_dir else root / "clips"
    out = []
    for r in _read_tsv(split_tsv):
        if r["path"] not in validated:
            continue
        stem = Path(r["path"]).stem
        audio = clips / (f"{stem}.wav" if audio_dir else r["path"])
        out.append(Utterance(
            utterance_id=stem, speaker_id=r.get("client_id", ""), audio_path=audio,
            reference_text=r["sentence"], language=language, dataset="common_voice",
            split=split, gender=r.get("gender", "") or "",
        ))
    return sorted(out, key=lambda u: u.utterance_id)


# ----------------------------------------------------------------------------- FLEURS
FLEURS_COLUMNS = ["id", "file_name", "raw_transcription", "transcription", "phonemes",
                  "num_samples", "gender"]


def read_fleurs_tsv(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8", newline="") as fh:
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= len(FLEURS_COLUMNS):
                rows.append(dict(zip(FLEURS_COLUMNS, parts)))
    return rows


def load_fleurs(root: str | Path, split: str, language: str = "ar") -> list[Utterance]:
    """Read FLEURS rows whose audio exists under ``<root>/<split>/``.

    ``raw_transcription`` (the original, un-normalized text) is the reference.
    """
    root = Path(root)
    tsv = root / f"{split}.tsv"
    if not tsv.is_file():
        raise FileNotFoundError(f"FLEURS metadata not found: {tsv}. Run scripts/prepare_arabic.py")
    out = []
    for r in read_fleurs_tsv(tsv):
        audio = root / split / r["file_name"]
        if not audio.is_file():
            continue
        out.append(Utterance(
            utterance_id=Path(r["file_name"]).stem, speaker_id="", audio_path=audio,
            reference_text=r["raw_transcription"], language=language, dataset="fleurs",
            split=split, chapter_id=r["id"], gender=r["gender"],
            sample_rate=16000, duration_s=int(r["num_samples"]) / 16000,
        ))
    return sorted(out, key=lambda u: u.utterance_id)


# ----------------------------------------------------------------------------- selection
def select_balanced(utterances: Iterable[Utterance], n: int, max_per_group: int, seed: int,
                    min_duration_s: float = 0.0, max_duration_s: float | None = None) -> list[Utterance]:
    """Seeded, speaker-balanced subset.

    Groups by speaker (or by sentence id when speakers are unknown, so one sentence is
    not over-represented), shuffles groups and members with ``seed``, then takes at most
    ``max_per_group`` per group in round-robin until ``n`` utterances are selected.
    """
    pool = [u for u in utterances
            if (u.duration_s is None or u.duration_s >= min_duration_s)
            and (max_duration_s is None or u.duration_s is None or u.duration_s <= max_duration_s)]
    groups: dict[str, list[Utterance]] = defaultdict(list)
    for u in sorted(pool, key=lambda u: u.utterance_id):
        key = u.speaker_id or (f"sentence:{u.chapter_id}" if u.chapter_id else u.utterance_id)
        groups[key].append(u)
    rng = random.Random(seed)
    keys = sorted(groups)
    rng.shuffle(keys)
    for k in keys:
        rng.shuffle(groups[k])
    selected: list[Utterance] = []
    for round_idx in range(max_per_group):
        for k in keys:
            if len(selected) >= n:
                break
            if round_idx < len(groups[k]):
                selected.append(groups[k][round_idx])
    return sorted(selected, key=lambda u: u.utterance_id)


# ----------------------------------------------------------------------------- manifests
def write_manifest(utterances: Iterable[Utterance], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        for u in utterances:
            row = asdict(u)
            row["audio_path"] = Path(u.audio_path).as_posix()
            w.writerow(row)
    return path


def read_manifest(path: str | Path) -> list[Utterance]:
    from src.paths import resolve_data_path
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Speech manifest not found: {path}. Run the data preparation scripts.")
    out = []
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            out.append(Utterance(
                utterance_id=r["utterance_id"], speaker_id=r["speaker_id"],
                audio_path=Path(resolve_data_path(r["audio_path"])), reference_text=r["reference_text"],
                language=r["language"], dataset=r["dataset"], split=r["split"],
                chapter_id=r.get("chapter_id", ""),
                duration_s=float(r["duration_s"]) if r.get("duration_s") else None,
                sample_rate=int(r["sample_rate"]) if r.get("sample_rate") else None,
                gender=r.get("gender", ""),
            ))
    return out


def audit_separation(dev: list[Utterance], test: list[Utterance]) -> dict:
    """Report speaker / utterance / sentence overlap between dev and test subsets."""
    def ids(us, attr):
        return {getattr(u, attr) for u in us if getattr(u, attr)}

    dev_spk, test_spk = ids(dev, "speaker_id"), ids(test, "speaker_id")
    speaker_ids_available = bool(dev_spk) and bool(test_spk)
    res = {
        "dev_utterances": len(dev),
        "test_utterances": len(test),
        "utterance_overlap": sorted(ids(dev, "utterance_id") & ids(test, "utterance_id")),
        "speaker_ids_available": speaker_ids_available,
        "dev_speakers": len(dev_spk),
        "test_speakers": len(test_spk),
        "speaker_overlap": sorted(dev_spk & test_spk) if speaker_ids_available else None,
    }
    if dev and dev[0].dataset == "fleurs":
        res["sentence_overlap"] = sorted(ids(dev, "chapter_id") & ids(test, "chapter_id"))
    res["passed"] = not res["utterance_overlap"] and not (res["speaker_overlap"] or []) \
        and not res.get("sentence_overlap")
    return res
