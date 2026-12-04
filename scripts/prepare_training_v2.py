"""Phase 2 (v2) training data for ClearSpeechNet v3/v4 - resumable, per-file, subset-only.

Sources (pinned revisions; downloads via src/download.py: HTTP Range resume, per-read timeout, retries):
  English speech : openslr/librispeech_asr clean/train.100 (14 parquet shards, 6.4 GB) -> ~25 h,
                   speaker-balanced round robin over all speakers; whole speakers held out for validation.
  Arabic speech  : pain/MASC transcripts + audio/train/train_01.tar.xz (clean_train) and
                   audio/dev/dev_01.tar.gz (clean_dev -> validation) -> ~25 h after filtering (rules below).
  Noise          : nguyenvulebinh/wham (restaurant/cafe/bar, CC BY-NC 4.0, research only). The HF copy merges
                   WHAM's official tr+cv (25,000 clips) and has no tt; train/validation are split HERE by
                   ORIGINAL RECORDING (noise_file), so no recording is shared. + the v1 MUSAN training noise.
Disk: free space is checked before every download; once a source is extracted and verified, its download
cache (parquet/tar) is deleted to stay within the disk budget (re-downloadable; not results or manifests).

MASC filtering rules (clean_train / clean_dev only, i.e. type == 'c'):
  1. duration 2.0-20.0 s
  2. transcript: non-empty, >= 3 words, >= 90 % of letters Arabic
  3. speaking rate 4-25 characters / second (non-space) - catches misaligned or truncated transcripts
  4. music / singing: no music words in the transcript (موسيقى، اغنية، غناء، [music], ♪ ...) and no
     repetitive lyrics (>= 8 words with < 40 % distinct words)
  5. at most 40 clips per YouTube video (speaker/channel proxy) to spread over many speakers
Clips are taken in archive order until the target hours are reached (deterministic).

Usage:
  python scripts/prepare_training_v2.py --librispeech --wham --masc --manifests
"""
from __future__ import annotations

import argparse
import io
import json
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
OUT = Path("data/train_v2")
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


# ----------------------------------------------------------------------------- LibriSpeech
def librispeech(target_h: float, val_speakers: int, seed: int) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    done = OUT / "librispeech" / "DONE.json"
    if done.is_file():
        log("[librispeech] already prepared")
        return
    files = sorted(s.rfilename for s in HfApi().dataset_info(LIBRI[0], revision=LIBRI[1]).siblings
                   if s.rfilename.startswith("clean/train.100/"))
    total = sum(hf_file_size(LIBRI[0], f, LIBRI[1]) for f in files) / 1e9
    ensure_space(total, f"LibriSpeech train-clean-100 ({len(files)} shards)")
    meta = []
    paths = []
    for f in files:  # pass 1: download + metadata (duration from the FLAC header)
        p = hf_download(LIBRI[0], f, LIBRI[1], log=log)
        paths.append(p)
        t = pq.read_table(p, columns=["id", "speaker_id", "chapter_id", "text", "audio"])
        for i, r in enumerate(t.to_pylist()):
            info = sf.info(io.BytesIO(r["audio"]["bytes"]))
            meta.append({"shard": str(p), "row": i, "id": r["id"], "speaker_id": str(r["speaker_id"]),
                         "chapter_id": str(r["chapter_id"]), "text": r["text"], "dur": info.frames / info.samplerate})
        log(f"[librispeech] {f}: {t.num_rows} utterances (total {len(meta)})")
    rng = random.Random(seed)
    by_spk = defaultdict(list)
    for m in sorted(meta, key=lambda m: m["id"]):
        if 1.0 <= m["dur"] <= 20.0:
            by_spk[m["speaker_id"]].append(m)
    speakers = sorted(by_spk)
    rng.shuffle(speakers)
    val = set(speakers[:val_speakers])
    for s in speakers:
        rng.shuffle(by_spk[s])
    chosen, hours, rnd = [], 0.0, 0
    train_spk = [s for s in speakers if s not in val]
    while hours < target_h and rnd < 500:  # round robin: one utterance per speaker per round
        for s in train_spk:
            if rnd < len(by_spk[s]) and hours < target_h:
                chosen.append(by_spk[s][rnd])
                hours += by_spk[s][rnd]["dur"] / 3600
        rnd += 1
    val_chosen = [m for s in sorted(val) for m in by_spk[s][:40]]
    keep = {(m["shard"], m["row"]): m for m in chosen + val_chosen}
    for p in paths:  # pass 2: write the selected FLAC bytes as stored (no re-encoding)
        rows = {r: m for (sh, r), m in keep.items() if sh == str(p)}
        if not rows:
            continue
        t = pq.read_table(p, columns=["audio"])
        audio = t.column("audio").to_pylist()
        for r, m in rows.items():
            d = OUT / "librispeech" / m["speaker_id"] / m["chapter_id"]
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{m['id']}.flac").write_bytes(audio[r]["bytes"])
    rows_out = [{**{k: m[k] for k in ("id", "speaker_id", "chapter_id", "text", "dur")},
                 "part": "val" if m["speaker_id"] in val else "train",
                 "path": (OUT / "librispeech" / m["speaker_id"] / m["chapter_id"] / f"{m['id']}.flac").as_posix()}
                for m in chosen + val_chosen]
    done.write_text(json.dumps({
        "source": f"{LIBRI[0]}@{LIBRI[1]} clean/train.100", "license": "CC BY 4.0",
        "train_hours": round(sum(r["dur"] for r in rows_out if r["part"] == "train") / 3600, 2),
        "val_hours": round(sum(r["dur"] for r in rows_out if r["part"] == "val") / 3600, 2),
        "train_speakers": len({r["speaker_id"] for r in rows_out if r["part"] == "train"}),
        "val_speakers": len(val), "selection": f"round robin over speakers, seed {seed}, 1-20 s",
        "utterances": rows_out}, ensure_ascii=False), encoding="utf-8")
    log(f"[librispeech] train {sum(r['part'] == 'train' for r in rows_out)} utts / "
        f"{hours:.1f} h over {len(train_spk)} speakers; val {len(val_chosen)} utts / {len(val)} speakers")
    drop_cache(paths)


# ----------------------------------------------------------------------------- WHAM!
def wham(val_fraction: float, seed: int) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    done = OUT / "wham" / "DONE.json"
    if done.is_file():
        log("[wham] already prepared")
        return
    rev = full_sha(*WHAM)
    files = sorted(s.rfilename for s in HfApi().dataset_info(WHAM[0], revision=rev).siblings
                   if s.rfilename.endswith(".parquet"))
    total = sum(hf_file_size(WHAM[0], f, rev) for f in files) / 1e9
    ensure_space(total, f"WHAM! noise ({len(files)} shards)")
    rows, paths = [], []
    (OUT / "wham" / "audio").mkdir(parents=True, exist_ok=True)
    for f in files:
        p = hf_download(WHAM[0], f, rev, log=log)
        paths.append(p)
        for r in pq.read_table(p, columns=["utterance_id", "noise_file", "audio"]).to_pylist():
            data = r["audio"]["bytes"]
            audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
            audio = audio.mean(axis=1)
            if sr != SR:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
            dst = OUT / "wham" / "audio" / Path(r["utterance_id"]).with_suffix(".flac").name
            if not dst.exists():
                sf.write(dst, audio, SR, subtype="PCM_16", format="FLAC")
            rows.append({"utterance_id": r["utterance_id"], "recording": r["noise_file"], "orig_sr": sr,
                         "dur": len(audio) / SR, "path": dst.as_posix()})
        log(f"[wham] {f}: total {len(rows)} clips")
    recs = sorted({r["recording"] for r in rows})
    random.Random(seed).shuffle(recs)
    val_recs = set(recs[:max(1, int(len(recs) * val_fraction))])
    for r in rows:
        r["part"] = "train_val" if r["recording"] in val_recs else "train"
    done.write_text(json.dumps({
        "source": f"{WHAM[0]}@{rev}", "license": "CC BY-NC 4.0 (research use only)",
        "note": "HF copy = official tr+cv merged, no tt; split here by original recording (no recording shared)",
        "recordings": len(recs), "val_recordings": len(val_recs),
        "hours": round(sum(r["dur"] for r in rows) / 3600, 2), "sample_rates": dict(Counter(r["orig_sr"] for r in rows)),
        "clips": rows}), encoding="utf-8")
    log(f"[wham] {len(rows)} clips, {len(recs)} recordings ({len(val_recs)} for validation)")
    drop_cache(paths)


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
    import pandas as pd

    done = OUT / "masc" / "DONE.json"
    if done.is_file():
        log("[masc] already prepared")
        return
    rev = full_sha(*MASC)
    out_rows, reasons = [], Counter()
    for split, archive, csv, hours_target in (("val", "audio/dev/dev_01.tar.gz", "transcript/dev/dev.csv", val_h),
                                              ("train", "audio/train/train_01.tar.xz", "transcript/train/train.csv",
                                               target_h)):
        df = pd.read_csv(hf_download(MASC[0], csv, rev, log=log))
        df["reason"] = [masc_filter(r) for r in df.to_dict("records")]
        reasons.update({f"{split}:{k}": v for k, v in df["reason"].fillna("kept").value_counts().items()})
        ok = df[df.reason.isna()].set_index("file_path")
        ensure_space(hf_file_size(MASC[0], archive, rev) / 1e9, f"MASC {archive}")
        path = hf_download(MASC[0], archive, rev, log=log)
        mode = "r|xz" if archive.endswith(".xz") else "r|gz"
        per_vid, hours = Counter(), 0.0
        d = OUT / "masc" / split
        d.mkdir(parents=True, exist_ok=True)
        with tarfile.open(path, mode) as tar:
            for m in tar:
                name = Path(m.name).name
                if not m.isfile() or name not in ok.index:
                    continue
                r = ok.loc[name]
                if per_vid[r.video_id] >= per_video:
                    continue
                audio, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32", always_2d=True)
                audio = audio.mean(axis=1)
                if sr != SR or not np.any(audio):
                    reasons[f"{split}:bad_audio"] += 1
                    continue
                dst = d / (Path(name).stem + ".flac")
                sf.write(dst, audio, SR, subtype="PCM_16", format="FLAC")
                per_vid[r.video_id] += 1
                hours += len(audio) / SR / 3600
                out_rows.append({"file": name, "video_id": r.video_id, "text": r.text, "dur": len(audio) / SR,
                                 "part": split, "path": dst.as_posix()})
                if hours >= hours_target:
                    break
        log(f"[masc] {split}: {hours:.2f} h from {len(per_vid)} videos ({archive})")
        drop_cache([path])
    done.write_text(json.dumps({
        "source": f"{MASC[0]}@{rev}", "license": "CC BY 4.0 (users agree not to identify speakers)",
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
    for root in (Path(cfg["languages"]["en"]["source_root"]), Path("data/samples/LibriSpeech")):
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
    for part, us in utts.items():
        write_manifest(us, mdir / f"train_speech_{part}.csv")

    # Noise: WHAM! (split by recording) + the v1 MUSAN training noise
    noises = [NoiseFile(Path(c["utterance_id"]).stem, "wham_restaurant", "wham", c["part"], f"wham/{Path(c['path']).name}",
                        c["path"], c["dur"], SR, "CC BY-NC 4.0 (research use only)") for c in wh["clips"]]
    musan_tr = read_noise_manifest("data/manifests/noise_train.csv")
    noises += musan_tr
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
        librispeech(a.hours, val_speakers=12, seed=a.seed)
    if a.wham:
        wham(val_fraction=0.1, seed=a.seed)
    if a.masc:
        masc(a.hours, val_h=1.5, per_video=40)
    if a.manifests:
        manifests()
    return 0


if __name__ == "__main__":
    sys.exit(main())
