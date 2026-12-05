"""MUSAN noise inventory, categorisation and dev/test separation.

Categories
----------
* ``background`` - files listed under "Background noises:" in MUSAN's
  ``noise/free-sound/ANNOTATIONS`` (ambient environments).
* ``other_noise`` - every other MUSAN noise file (technical and non-technical sounds:
  DTMF, phones, horns, thunder, ...).
* ``speech`` - MUSAN ``speech/`` (interfering speech; only with a local full MUSAN copy,
  the pinned HF mirror does not contain speech audio).

Separation: each noise *file* is assigned to exactly one of dev/test (seeded,
stratified by category). Mixtures for a part may only draw from that part's files.
"""
from __future__ import annotations

import csv
import random
from dataclasses import asdict, dataclass, fields
from pathlib import Path

WAV_BYTES_PER_SECOND = 16_000 * 2  # MUSAN: 16 kHz, 16-bit mono


@dataclass(frozen=True)
class NoiseFile:
    noise_id: str
    category: str
    source: str            # MUSAN sub-collection, e.g. free-sound, sound-bible, librivox
    part: str              # dev | test | unassigned
    rel_path: str          # path inside the MUSAN tree, e.g. noise/free-sound/noise-free-sound-0001.wav
    path: str = ""         # local file path once available
    duration_s: float = 0.0
    sample_rate: int = 0
    license: str = ""


NOISE_FIELDS = [f.name for f in fields(NoiseFile)]
SOURCE_LICENSES = {
    "free-sound": "Public Domain (Freesound), via MUSAN (OpenSLR 17)",
    "sound-bible": "Public Domain / CC BY 3.0 per MUSAN sound-bible LICENSE, via MUSAN (OpenSLR 17)",
    "librivox": "Public Domain (LibriVox), via MUSAN (OpenSLR 17)",
    "us-gov": "Public Domain (US Government), via MUSAN (OpenSLR 17)",
}


def parse_background_annotations(text: str) -> set[str]:
    """IDs listed under 'Background noises:' in MUSAN noise/free-sound/ANNOTATIONS."""
    ids, active = set(), False
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.endswith(":"):
            active = line.lower().startswith("background")
            continue
        if active:
            ids.add(line)
    return ids


def categorize(rel_path: str, background_ids: set[str]) -> tuple[str, str] | None:
    parts = rel_path.split("/")
    if len(parts) != 3 or not parts[2].endswith(".wav"):
        return None
    top, source, fname = parts
    stem = fname[:-4]
    if top == "noise":
        return ("background" if stem in background_ids else "other_noise"), source
    if top == "speech":
        return "speech", source
    return None


def inventory_from_listing(files: dict[str, int], background_ids: set[str]) -> list[NoiseFile]:
    """``files`` maps MUSAN-relative path -> size in bytes (duration estimated from size)."""
    out = []
    for rel, size in sorted(files.items()):
        cat = categorize(rel, background_ids)
        if cat is None:
            continue
        category, source = cat
        out.append(NoiseFile(
            noise_id=Path(rel).stem, category=category, source=source, part="unassigned",
            rel_path=rel, duration_s=max(size - 44, 0) / WAV_BYTES_PER_SECOND,
            license=SOURCE_LICENSES.get(source, "see MUSAN LICENSE"),
        ))
    return out


def inventory_hf(repo: str, revision: str) -> list[NoiseFile]:
    from huggingface_hub import HfApi, hf_hub_download

    info = HfApi().dataset_info(repo, revision=revision, files_metadata=True)
    files = {s.rfilename: (s.size or 0) for s in info.siblings}
    ann = Path(hf_hub_download(repo, "noise/free-sound/ANNOTATIONS", repo_type="dataset", revision=revision))
    return inventory_from_listing(files, parse_background_annotations(ann.read_text(encoding="utf-8")))


def inventory_local(musan_root: str | Path) -> list[NoiseFile]:
    root = Path(musan_root)
    ann = root / "noise" / "free-sound" / "ANNOTATIONS"
    bg = parse_background_annotations(ann.read_text(encoding="utf-8")) if ann.is_file() else set()
    files = {p.relative_to(root).as_posix(): p.stat().st_size
             for top in ("noise", "speech") for p in (root / top).glob("*/*.wav")}
    inv = inventory_from_listing(files, bg)
    return [NoiseFile(**{**asdict(n), "path": str(root / n.rel_path)}) for n in inv]


def split_noise(inventory: list[NoiseFile], per_category_per_part: int, categories: list[str],
                min_duration_s: float, seed: int) -> list[NoiseFile]:
    """Seeded, category-stratified, file-disjoint dev/test selection."""
    rng = random.Random(seed)
    chosen: list[NoiseFile] = []
    for cat in categories:
        cands = sorted((n for n in inventory if n.category == cat), key=lambda n: n.rel_path)
        long_enough = [n for n in cands if n.duration_s >= min_duration_s]
        pool = long_enough if len(long_enough) >= 2 * per_category_per_part else cands
        if len(pool) < 2:
            raise ValueError(f"Not enough noise files in category '{cat}' ({len(pool)})")
        rng.shuffle(pool)
        k = min(per_category_per_part, len(pool) // 2)
        for part, subset in (("dev", pool[:k]), ("test", pool[k:2 * k])):
            chosen += [NoiseFile(**{**asdict(n), "part": part}) for n in subset]
    return sorted(chosen, key=lambda n: (n.part, n.category, n.noise_id))


def write_noise_manifest(noises: list[NoiseFile], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=NOISE_FIELDS)
        w.writeheader()
        for n in noises:
            w.writerow(asdict(n))
    return path


def read_noise_manifest(path: str | Path, part: str | None = None) -> list[NoiseFile]:
    from src.paths import resolve_data_path
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Noise manifest not found: {path}. Run scripts/prepare_noise.py")
    with open(path, encoding="utf-8", newline="") as fh:
        rows = [NoiseFile(**{**r, "path": resolve_data_path(r["path"]), "duration_s": float(r["duration_s"]), "sample_rate": int(r["sample_rate"] or 0)})
                for r in csv.DictReader(fh)]
    return [n for n in rows if part is None or n.part == part]


def audit_noise_separation(noises: list[NoiseFile]) -> dict:
    dev = {n.rel_path for n in noises if n.part == "dev"}
    test = {n.rel_path for n in noises if n.part == "test"}
    overlap = sorted(dev & test)
    return {"dev_files": len(dev), "test_files": len(test), "file_overlap": overlap, "passed": not overlap}
