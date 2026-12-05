"""Phase 2 (v2) training data for ClearSpeechNet v3/v4 - resumable, per-file, subset-only.

Sources (pinned revisions; downloads via src/download.py: HTTP Range resume, per-read timeout, retries):
  English speech : openslr/librispeech_asr clean/train.100 (14 parquet shards, 6.4 GB) -> ~25 h,
                   speaker-balanced: an equal time quota per speaker over all 251 speakers (shard by shard,
                   one shard on disk at a time); whole speakers (hash-chosen, ~5 %) held out for validation.
  Arabic speech  : pain/MASC transcripts + audio/train/train_01.tar.xz (clean_train) and
                   audio/dev/dev_01.tar.gz (clean_dev -> validation) -> ~25 h after filtering (rules below).
  Noise          : nguyenvulebinh/wham (restaurant/cafe/bar, CC BY-NC 4.0, research only). The HF copy merges
                   WHAM's official tr+cv (25,000 clips) and has no tt; train/validation are split HERE by
                   ORIGINAL RECORDING (noise_file), so no recording is shared. + the v1 MUSAN training noise.
Disk / memory: free space is checked before every download; parquet shards are read in small batches and
deleted right after their clips are extracted; MASC archives are STREAMED (src/download.ResumableHTTPReader,
resumes mid-stream) so only the kept clips ever touch the disk. Progress is saved per shard (state.json).

MASC filtering rules (clean_train / clean_dev only, i.e. type == 'c'):
  1. duration 2.0-20.0 s
  2. transcript: non-empty, >= 3 words, >= 90 % of letters Arabic
  3. speaking rate 4-25 characters / second (non-space) - catches misaligned or truncated transcripts
  4. music / singing: no music words in the transcript (موسيقى، اغنية، غناء، [music], ♪ ...) and no
     repetitive lyrics (>= 8 words with < 40 % distinct words)
  5. at most 40 clips per YouTube video (speaker/channel proxy) to spread over many speakers
Clips are taken in archive order until the target hours are reached (deterministic). WHAM!: first 6 of
10 shards (disk budget).

Usage:
  python scripts/prepare_training_v2.py --librispeech --wham --masc --manifests
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.download import CACHE, disk_free_gb, hf_download, hf_file_size  # noqa: E402

LIBRI = ("openslr/librispeech_asr", "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1")
MASC = ("pain/MASC", "99bfbcb394b70e43d6f4ff21a9f61496808b3574")
WHAM = ("nguyenvulebinh/wham", "32f5f99a4e1163ee3bc2d05e9b4789534a4ef4d6")
from src.paths import data_root, resolve_data_path  # noqa: E402
OUT = data_root() / "train_v2"  # data root is configurable (OneDrive)
SR = 16000
MUSIC_WORDS = ("موسيقى", "موسيقي", "اغنيه", "اغنية", "أغنية", "غناء", "يغني", "[music]", "♪", "music", "تصفيق")
_AR = re.compile(r"[ء-ي]")


def log(msg: str) -> None:
    print(msg, flush=True)


def full_sha(repo: str, rev: str) -> str:
    from huggingface_hub import HfApi
    return HfApi().dataset_info(repo, revision=rev).sha


def ensure_space(gb_needed: float, what: str, margin: float = 4.0) -> None:
    free = disk_free_gb()
    log(f"[disk] {what}: needs ~{gb_needed:.2f} GB, free {free:.1f} GB")
    if free < gb_needed + margin:
        raise SystemExit(f"Not enough disk for {what}: free {free:.1f} GB < {gb_needed:.1f} + {margin} GB margin. "
                         f"Free space and run again (completed steps are skipped).")


def drop_cache(paths: list[Path]) -> None:
    freed = 0
    for p in paths:
        if p.is_file() and str(p.resolve()).startswith(str(CACHE.resolve())):
            freed += p.stat().st_size
            p.unlink()
    log(f"[disk] removed {freed / 1e9:.2f} GB of download cache")


# ----------------------------------------------------------------------------- shared helpers
def hashed_fraction(key: str, seed: int) -> float:
    """Deterministic pseudo-random number in [0, 1) for a key (speaker / recording) - order independent."""
    import zlib
    return (zlib.crc32(f"{seed}:{key}".encode("utf-8")) % 100000) / 100000.0


def write_flac_atomic(dst: Path, audio) -> None:
    """Write to a temporary name and rename: a killed process never leaves a truncated file under dst."""
    tmp = dst.with_name(dst.stem + ".part.flac")
    sf.write(tmp, audio, SR, subtype="PCM_16", format="FLAC")
    tmp.replace(dst)


def audio_ok(path, max_frames: int = 16_000 * 3600) -> bool:
    """Header sane (0 < frames < 1 h at 16 kHz) and the last second decodes (catches truncated files)."""
    try:
        fr = sf.info(path).frames
        if not 0 < fr < max_frames:
            return False
        sf.read(path, start=max(0, fr - 16_000), dtype="float32")
        return True
    except Exception:
        return False


def load_state(path: Path, default: dict) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


# ----------------------------------------------------------------------------- LibriSpeech
LIBRI_SPEAKERS = 251  # official train-clean-100 speaker count (verified against the data at the end)


def librispeech(target_h: float, val_fraction: float, seed: int) -> None:
    """Shard by shard (low memory, one shard on disk at a time): per-speaker quota, val speakers by hash."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    root = OUT / "librispeech"
    done = root / "DONE.json"
    if done.is_file():
        log("[librispeech] already prepared")
        return
    st_path = root / "state.json"
    st = load_state(st_path, {"processed": [], "used_s": {}, "rows": []})
    files = sorted(s.rfilename for s in HfApi().dataset_info(LIBRI[0], revision=LIBRI[1]).siblings
                   if s.rfilename.startswith("clean/train.100/"))
    n_val = round(LIBRI_SPEAKERS * val_fraction)
    quota_s = target_h * 3600 / (LIBRI_SPEAKERS - n_val)
    is_val = lambda spk: hashed_fraction(spk, seed) < val_fraction  # noqa: E731
    log(f"[librispeech] per-speaker quota {quota_s / 60:.1f} min; val = speakers with hash < {val_fraction}")
    for f in files:
        if f in st["processed"]:
            continue
        ensure_space(hf_file_size(LIBRI[0], f, LIBRI[1]) / 1e9 + 0.2, f"LibriSpeech {f}")
        p = hf_download(LIBRI[0], f, LIBRI[1], log=log)
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=128, columns=["id", "speaker_id", "chapter_id", "text", "audio"]):
            for r in batch.to_pylist():
                spk = str(r["speaker_id"])
                data = r["audio"]["bytes"]
                info = sf.info(io.BytesIO(data))
                dur = info.frames / info.samplerate
                if not 1.0 <= dur <= 20.0:
                    continue
                val = is_val(spk)
                cap = 6 * 60.0 if val else quota_s  # val speakers: ~6 min each
                if st["used_s"].get(spk, 0.0) >= cap:
                    continue
                d = root / spk / str(r["chapter_id"])
                d.mkdir(parents=True, exist_ok=True)
                dst = d / f"{r['id']}.flac"
                dst.write_bytes(data)  # FLAC bytes as stored, no re-encoding
                st["used_s"][spk] = st["used_s"].get(spk, 0.0) + dur
                st["rows"].append({"id": r["id"], "speaker_id": spk, "chapter_id": str(r["chapter_id"]),
                                   "text": r["text"], "dur": dur, "part": "val" if val else "train", "path": dst.as_posix()})
        del pf
        st["processed"].append(f)
        save_state(st_path, st)
        drop_cache([p])
        tr = sum(r["dur"] for r in st["rows"] if r["part"] == "train") / 3600
        log(f"[librispeech] {f} done: train {tr:.1f} h so far, {len(st['used_s'])} speakers")
    rows = st["rows"]
    spk_tr = {r["speaker_id"] for r in rows if r["part"] == "train"}
    spk_va = {r["speaker_id"] for r in rows if r["part"] == "val"}
    done.write_text(json.dumps({
        "source": f"{LIBRI[0]}@{LIBRI[1]} clean/train.100", "license": "CC BY 4.0",
        "selection": f"per-speaker quota {quota_s / 60:.1f} min (shuffle-free, archive order), utterances 1-20 s; "
                     f"validation = whole speakers with crc32 hash < {val_fraction} (seed {seed})",
        "speakers_seen": len(st["used_s"]), "train_speakers": len(spk_tr), "val_speakers": len(spk_va),
        "train_hours": round(sum(r["dur"] for r in rows if r["part"] == "train") / 3600, 2),
        "val_hours": round(sum(r["dur"] for r in rows if r["part"] == "val") / 3600, 2),
        "utterances": rows}, ensure_ascii=False), encoding="utf-8")
    log(f"[librispeech] train {len(spk_tr)} speakers / val {len(spk_va)} speakers written")


# ----------------------------------------------------------------------------- WHAM!
def wham(val_fraction: float, seed: int, max_shards: int) -> None:
    """Shard by shard with cache deletion; train/val split by ORIGINAL RECORDING (hash), max_shards for disk."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    root = OUT / "wham"
    done = root / "DONE.json"
    if done.is_file():
        log("[wham] already prepared")
        return
    st_path = root / "state.json"
    st = load_state(st_path, {"processed": [], "clips": []})
    files = sorted(s.rfilename for s in HfApi().dataset_info(WHAM[0], revision=WHAM[1]).siblings
                   if s.rfilename.endswith(".parquet"))[:max_shards]
    (root / "audio").mkdir(parents=True, exist_ok=True)
    for f in files:
        if f in st["processed"]:
            continue
        ensure_space(hf_file_size(WHAM[0], f, WHAM[1]) / 1e9 + 0.6, f"WHAM {f}")
        p = hf_download(WHAM[0], f, WHAM[1], log=log)
        import soxr  # light resampler (librosa + numba cost ~0.5 GB RAM here)
        for batch in pq.ParquetFile(p, pre_buffer=False).iter_batches(batch_size=16, columns=["utterance_id", "noise_file", "audio"]):
            for r in batch.to_pylist():
                audio, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
                audio = audio.mean(axis=1)
                if sr != SR:
                    audio = soxr.resample(audio, sr, SR, quality="HQ").astype(np.float32)
                dst = root / "audio" / Path(r["utterance_id"]).with_suffix(".flac").name
                if not dst.exists():
                    write_flac_atomic(dst, audio)
                part = "train_val" if hashed_fraction(r["noise_file"], seed) < val_fraction else "train"
                st["clips"].append({"utterance_id": r["utterance_id"], "recording": r["noise_file"], "orig_sr": sr,
                                    "dur": len(audio) / SR, "part": part, "path": dst.as_posix()})
        st["processed"].append(f)
        save_state(st_path, st)
        drop_cache([p])
        log(f"[wham] {f} done: {len(st['clips'])} clips")
    clips = st["clips"]
    recs = {c["recording"] for c in clips}
    done.write_text(json.dumps({
        "source": f"{WHAM[0]}@{WHAM[1]}", "license": "CC BY-NC 4.0 (research use only)",
        "note": f"HF copy = official tr+cv merged, no tt; first {max_shards} of 10 shards; split here by original "
                f"recording (crc32 hash < {val_fraction}), so no recording is shared between train and validation",
        "recordings": len(recs), "val_recordings": len({c["recording"] for c in clips if c["part"] == "train_val"}),
        "hours": round(sum(c["dur"] for c in clips) / 3600, 2),
        "sample_rates": dict(Counter(c["orig_sr"] for c in clips)), "clips": clips}), encoding="utf-8")
    log(f"[wham] {len(clips)} clips from {len(recs)} recordings")


# ----------------------------------------------------------------------------- MASC
def masc_filter(row: dict) -> str | None:
    """Return the rejection reason, or None if the clip passes (rules in the module docstring)."""
    text = str(row["text"] or "").strip()
    dur = float(row["duration"])
    if row["type"] != "c":
        return "not_clean"
    if not 2.0 <= dur <= 20.0:
        return "duration"
    words = text.split()
    letters = [c for c in text if c.isalpha()]
    if len(words) < 3 or not letters:
        return "short_transcript"
    if sum(bool(_AR.match(c)) for c in letters) / len(letters) < 0.9:
        return "non_arabic"
    rate = len(text.replace(" ", "")) / dur
    if not 4.0 <= rate <= 25.0:
        return "speaking_rate"
    low = text.lower()
    if any(w in low for w in MUSIC_WORDS):
        return "music_word"
    if len(words) >= 8 and len(set(words)) / len(words) < 0.4:
        return "repetitive"
    return None


def masc(target_h: float, val_h: float, per_video: int) -> None:
    """Stream the archives over HTTP (nothing stored but the kept clips).

    Low memory: the transcript CSVs are read row by row and only accepted clips are kept (file -> video, text).
    Restartable: kept clips are recorded in state_<split>.json every 200 clips; after a restart the archive is
    streamed again from the start (xz/gz streams cannot be resumed mid-archive), clips already on disk and in
    the state are skipped, and a finished split is not streamed again.
    """
    import csv as _csv

    from huggingface_hub import hf_hub_url

    from src.download import ResumableHTTPReader

    root = OUT / "masc"
    done = root / "DONE.json"
    if done.is_file():
        log("[masc] already prepared")
        return
    out_rows, reasons = [], Counter()
    for split, archive, csv, hours_target in (("val", "audio/dev/dev_01.tar.gz", "transcript/dev/dev.csv", val_h),
                                              ("train", "audio/train/train_01.tar.xz", "transcript/train/train.csv",
                                               target_h)):
        st_path = root / f"state_{split}.json"
        st = load_state(st_path, {"finished": False, "rows": [], "reasons": {}})
        if st["finished"]:
            out_rows += st["rows"]
            reasons.update(st["reasons"])
            log(f"[masc] {split}: already finished ({len(st['rows'])} clips)")
            continue
        ok: dict[str, tuple[str, str]] = {}
        split_reasons = Counter()
        with open(hf_download(MASC[0], csv, MASC[1], log=log), encoding="utf-8", newline="") as fh:
            for row in _csv.DictReader(fh):
                why = masc_filter(row)
                split_reasons[f"{split}:{why or 'kept'}"] += 1
                if why is None and row["file_path"] not in ok:
                    ok[row["file_path"]] = (row["video_id"], row["text"])
        rows = st["rows"]
        have = {r["file"] for r in rows}
        per_vid = Counter(r["video_id"] for r in rows)
        hours = sum(r["dur"] for r in rows) / 3600
        if hours < hours_target:
            ensure_space((hours_target - hours) * 3600 * 32000 / 1e9, f"MASC {split} clips (~{hours_target} h as FLAC)")
            stream = ResumableHTTPReader(hf_hub_url(MASC[0], archive, repo_type="dataset", revision=MASC[1]), log=log)
            mode = "r|xz" if archive.endswith(".xz") else "r|gz"
            d = root / split
            d.mkdir(parents=True, exist_ok=True)
            with tarfile.open(fileobj=io.BufferedReader(stream, 1 << 20), mode=mode) as tar:
                for m in tar:
                    name = Path(m.name).name
                    if not m.isfile() or name not in ok or name in have:
                        continue
                    video_id, text = ok[name]
                    if per_vid[video_id] >= per_video:
                        continue
                    audio, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32", always_2d=True)
                    audio = audio.mean(axis=1)
                    if sr != SR or not np.any(audio):
                        split_reasons[f"{split}:bad_audio"] += 1
                        continue
                    dst = d / (Path(name).stem + ".flac")
                    write_flac_atomic(dst, audio)
                    per_vid[video_id] += 1
                    hours += len(audio) / SR / 3600
                    rows.append({"file": name, "video_id": video_id, "text": text, "dur": len(audio) / SR,
                                 "part": split, "path": dst.as_posix()})
                    have.add(name)
                    if len(rows) % 200 == 0:
                        save_state(st_path, {"finished": False, "rows": rows, "reasons": dict(split_reasons)})
                        log(f"[masc] {split}: {hours:.2f} h kept, {stream.pos / 1e9:.2f} GB streamed")
                    if hours >= hours_target:
                        break
            stream.close()
            log(f"[masc] {split}: {hours:.2f} h from {len(per_vid)} videos ({stream.pos / 1e9:.2f} GB of {archive} streamed)")
        save_state(st_path, {"finished": True, "rows": rows, "reasons": dict(split_reasons)})
        out_rows += rows
        reasons.update(split_reasons)
    done.write_text(json.dumps({
        "source": f"{MASC[0]}@{MASC[1]}", "license": "CC BY 4.0 (users agree not to identify speakers)",
        "filters": "see scripts/prepare_training_v2.py docstring", "per_video_cap": per_video,
        "rejections": dict(reasons),
        "train_hours": round(sum(r["dur"] for r in out_rows if r["part"] == "train") / 3600, 2),
        "val_hours": round(sum(r["dur"] for r in out_rows if r["part"] == "val") / 3600, 2),
        "clips": out_rows}, ensure_ascii=False), encoding="utf-8")


# ----------------------------------------------------------------------------- manifests + audit
def manifests() -> dict:
    """Write data/manifests/v2/train_speech_{train,val}.csv, noise_train.csv and train_audit.json."""
    from src.config import load_config, noise_manifest_path
    from src.dataset import Utterance, read_fleurs_tsv, write_manifest
    from src.noise import NoiseFile, read_noise_manifest, write_noise_manifest
    from src.text_normalization import ArabicNormalizer

    cfg = load_config()
    mdir = Path(cfg["paths"]["manifests"])
    ls = json.loads((OUT / "librispeech" / "DONE.json").read_text(encoding="utf-8"))
    ms = json.loads((OUT / "masc" / "DONE.json").read_text(encoding="utf-8"))
    wh = json.loads((OUT / "wham" / "DONE.json").read_text(encoding="utf-8"))
    audit: dict = {"sources": {"librispeech": ls["source"], "masc": ms["source"], "wham": wh["source"]}}

    # English: speakers vs. every speaker of the official dev/test partitions we hold
    eval_spk = set()
    for root in (Path(cfg["languages"]["en"]["source_root"]), Path(resolve_data_path("data/samples/LibriSpeech"))):
        for split in ("dev-clean", "test-clean"):
            if (root / split).is_dir():
                eval_spk |= {d.name for d in (root / split).iterdir() if d.is_dir()}
    en = ls["utterances"]
    en_tr_spk = {u["speaker_id"] for u in en if u["part"] == "train"}
    en_va_spk = {u["speaker_id"] for u in en if u["part"] == "val"}
    audit["en_eval_speakers_checked"] = len(eval_spk)
    audit["en_speaker_overlap_with_eval"] = sorted((en_tr_spk | en_va_spk) & eval_spk)
    audit["en_train_val_speaker_overlap"] = sorted(en_tr_spk & en_va_spk)

    # Arabic: MASC sentences vs. every FLEURS dev/test sentence (strong normalisation: MASC text is pre-normalised)
    norm = ArabicNormalizer(normalize_alef=True, normalize_alef_maqsura=True, normalize_taa_marbuta=True)
    fleurs = set()
    for split in ("dev", "test"):
        tsv = Path(cfg["languages"]["ar"]["source_root"]) / f"{split}.tsv"
        fleurs |= {norm(r["raw_transcription"]) for r in read_fleurs_tsv(tsv)}
    ar_all = ms["clips"]
    dropped = [c for c in ar_all if norm(c["text"]) in fleurs]
    ar = [c for c in ar_all if norm(c["text"]) not in fleurs]
    tr_vid = {c["video_id"] for c in ar if c["part"] == "train"}
    leak_val = [c for c in ar if c["part"] == "val" and c["video_id"] in tr_vid]
    ar = [c for c in ar if not (c["part"] == "val" and c["video_id"] in tr_vid)]
    audit["ar_fleurs_sentences_checked"] = len(fleurs)
    audit["ar_clips_removed_sentence_overlap"] = len(dropped)
    audit["ar_val_clips_removed_video_overlap"] = len(leak_val)
    audit["ar_speaker_overlap_with_eval"] = ("cannot be ruled out: FLEURS has no speaker IDs and MASC only video IDs; "
                                             "different sources (YouTube vs. read FLEURS recordings)")

    utts = {"train": [], "val": []}
    for u in en:
        utts[u["part"]].append(Utterance(u["id"], u["speaker_id"], Path(u["path"]), u["text"], language="en",
                                         dataset="librispeech", split="train-clean-100", chapter_id=u["chapter_id"],
                                         duration_s=round(u["dur"], 4), sample_rate=SR))
    for c in ar:
        utts[c["part"]].append(Utterance(Path(c["file"]).stem, f"video:{c['video_id']}", Path(c["path"]), c["text"],
                                         language="ar", dataset="masc", split=f"clean_{'train' if c['part'] == 'train' else 'dev'}",
                                         duration_s=round(c["dur"], 4), sample_rate=SR))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        bad_speech = {str(u.audio_path) for u, ok in zip([u for us in utts.values() for u in us],
                      ex.map(lambda u: audio_ok(resolve_data_path(str(u.audio_path))), [u for us in utts.values() for u in us])) if not ok}
    utts = {p: [u for u in us if str(u.audio_path) not in bad_speech] for p, us in utts.items()}
    for part, us in utts.items():
        write_manifest(us, mdir / f"train_speech_{part}.csv")

    # Noise: WHAM! (split by recording) + the v1 MUSAN training noise
    noises = [NoiseFile(Path(c["utterance_id"]).stem, "wham_restaurant", "wham", c["part"], f"wham/{Path(c['path']).name}",
                        c["path"], c["dur"], SR, "CC BY-NC 4.0 (research use only)") for c in wh["clips"]]
    musan_tr = read_noise_manifest(resolve_data_path("data/manifests/noise_train.csv"))
    noises += musan_tr
    with ThreadPoolExecutor(8) as ex:
        bad_noise = {n.path for n, ok in zip(noises, ex.map(lambda n: audio_ok(resolve_data_path(n.path)), noises)) if not ok}
    noises = [n for n in noises if n.path not in bad_noise]
    audit["corrupt_files_dropped"] = sorted(bad_speech | bad_noise)  # unreadable / truncated audio, excluded
    write_noise_manifest(noises, mdir / "noise_train.csv")
    eval_noise = {n.rel_path for n in read_noise_manifest(noise_manifest_path(cfg))}
    rec_part = defaultdict(set)
    for c in wh["clips"]:
        rec_part[c["recording"]].add(c["part"])
    audit["noise_overlap_with_eval"] = sorted({n.rel_path for n in noises} & eval_noise)
    audit["wham_recordings_in_both_train_and_val"] = sorted(r for r, p in rec_part.items() if len(p) > 1)

    hours = lambda xs: round(sum(x.duration_s for x in xs) / 3600, 2)  # noqa: E731
    audit["hours"] = {f"{lang}_{part}": hours([u for u in utts[part] if u.language == lang])
                      for part in ("train", "val") for lang in ("en", "ar")}
    audit["noise_hours"] = {p: round(sum(n.duration_s for n in noises if n.part == p) / 3600, 2) for p in ("train", "train_val")}
    audit["both_languages_present"] = all(audit["hours"][k] > 0 for k in audit["hours"])
    audit["passed"] = audit["both_languages_present"] and not (
        audit["en_speaker_overlap_with_eval"] or audit["en_train_val_speaker_overlap"]
        or audit["noise_overlap_with_eval"] or audit["wham_recordings_in_both_train_and_val"])
    (mdir / "train_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    log(json.dumps({k: v for k, v in audit.items() if not isinstance(v, list) or v}, indent=2, ensure_ascii=False))
    if not audit["passed"]:
        raise SystemExit("Training data audit FAILED")
    return audit


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--librispeech", action="store_true")
    p.add_argument("--wham", action="store_true")
    p.add_argument("--masc", action="store_true")
    p.add_argument("--manifests", action="store_true", help="build v2 training manifests + leakage audit")
    p.add_argument("--hours", type=float, default=25.0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    if a.librispeech:
        librispeech(a.hours, val_fraction=0.05, seed=a.seed)
    if a.wham:
        wham(val_fraction=0.1, seed=a.seed, max_shards=6)
    if a.masc:
        masc(a.hours, val_h=1.5, per_video=40)
    if a.manifests:
        manifests()
    return 0


if __name__ == "__main__":
    sys.exit(main())
