"""Controlled additive noise mixing at a target SNR (identical for English and Arabic).

SNR definition: whole-utterance power ratio  SNR = 10 log10( sum s^2 / sum (g n)^2 ),
where ``n`` is the noise segment aligned with the utterance and ``g`` the noise gain.

Clipping prevention: if the mixture peak exceeds ``peak_limit`` the *whole* mixture
(speech and scaled noise together) is multiplied by ``clip_scale < 1``; this keeps the
SNR unchanged and never hard-clips.

Reproducibility: per utterance, a generator seeded with (global seed, crc32(utt_id))
draws the noise file and offset once; the same noise segment is reused at every SNR,
so SNR conditions differ only in noise gain. All parameters are written to the
mixture manifest.
"""
from __future__ import annotations

import csv
import zlib
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from .audio_io import TARGET_SAMPLE_RATE, load_audio, save_audio
from .dataset import Utterance
from .noise import NoiseFile

EPS = 1e-12


class MixingError(ValueError):
    pass


@dataclass(frozen=True)
class MixResult:
    noisy: np.ndarray
    noise_gain: float
    clip_scale: float
    achieved_snr_db: float
    peak: float


def signal_power(x: np.ndarray) -> float:
    return float(np.mean(np.square(x, dtype=np.float64)))


def measure_snr_db(speech: np.ndarray, noise: np.ndarray) -> float:
    return 10.0 * np.log10(np.sum(np.square(speech, dtype=np.float64)) /
                           max(np.sum(np.square(noise, dtype=np.float64)), EPS))


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float, peak_limit: float = 0.99) -> MixResult:
    """Mix ``noise`` (same length as ``speech``) into ``speech`` at ``snr_db``."""
    if len(speech) != len(noise):
        raise MixingError("speech and noise segment must have equal length")
    ps, pn = signal_power(speech), signal_power(noise)
    if ps < EPS:
        raise MixingError("speech signal is silent")
    if pn < EPS:
        raise MixingError("noise segment is silent")
    gain = float(np.sqrt(ps / (pn * 10.0 ** (snr_db / 10.0))))
    scaled_noise = gain * noise
    mix = speech.astype(np.float64) + scaled_noise
    peak = float(np.max(np.abs(mix)))
    clip_scale = 1.0 if peak <= peak_limit else peak_limit / peak
    mix *= clip_scale
    achieved = measure_snr_db(clip_scale * speech, clip_scale * scaled_noise)
    return MixResult(mix.astype(np.float32), gain, clip_scale, float(achieved), float(np.max(np.abs(mix))))


def utterance_rng(seed: int, utterance_id: str, stream: int = 0) -> np.random.Generator:
    """Independent RNG stream per (seed, utterance, purpose): 0 = noise file, 1 = offset."""
    return np.random.default_rng([seed, zlib.crc32(utterance_id.encode("utf-8")), stream])


def noise_segment(noise: np.ndarray, length: int, rng: np.random.Generator) -> tuple[np.ndarray, int, bool]:
    """Random aligned segment of ``length`` samples; loops the noise if it is too short."""
    looped = len(noise) < length
    if looped:
        noise = np.tile(noise, int(np.ceil(length / len(noise))) + 1)
    offset = int(rng.integers(0, len(noise) - length + 1))
    return noise[offset:offset + length], offset, looped


@dataclass
class MixtureRecord:
    mixture_id: str
    language: str
    dataset: str
    split: str
    part: str
    utterance_id: str
    speaker_id: str
    reference_text: str
    condition: str              # clean | snr20 | snr10 | snr0
    snr_db: float | None
    clean_path: str
    mixture_path: str
    noise_id: str = ""
    noise_category: str = "none"
    noise_path: str = ""
    noise_offset_samples: int | None = None
    noise_looped: bool | None = None
    noise_gain: float | None = None
    clip_scale: float | None = None
    achieved_snr_db: float | None = None
    peak: float | None = None
    seed: int | None = None
    duration_s: float | None = None


MIXTURE_FIELDS = [f.name for f in fields(MixtureRecord)]


def condition_name(snr_db: float | None) -> str:
    return "clean" if snr_db is None else f"snr{int(snr_db) if float(snr_db).is_integer() else snr_db}"


def assign_noises(utterances: list[Utterance], noises: list[NoiseFile], seed: int) -> dict[str, NoiseFile]:
    """Balanced category assignment (round-robin over a seeded utterance order),
    then a seeded noise file within the category for each utterance."""
    if not noises:
        raise MixingError("no noise files for this part")
    categories = sorted({n.category for n in noises})
    order = sorted(utterances, key=lambda u: u.utterance_id)
    np.random.default_rng(seed).shuffle(order)
    out = {}
    for i, u in enumerate(order):
        cat = categories[i % len(categories)]
        cands = sorted((n for n in noises if n.category == cat), key=lambda n: n.noise_id)
        out[u.utterance_id] = cands[int(utterance_rng(seed, u.utterance_id).integers(0, len(cands)))]
    return out


def generate_mixtures(utterances: list[Utterance], noises: list[NoiseFile], snrs_db: list[float],
                      out_dir: str | Path, part: str, seed: int, peak_limit: float = 0.99,
                      snr_tolerance_db: float = 0.05) -> list[MixtureRecord]:
    """Create clean + noisy conditions for each utterance and return manifest records."""
    if any(n.part != part for n in noises):
        raise MixingError(f"noise files from another part supplied for part '{part}'")
    out_dir = Path(out_dir)
    assignment = assign_noises(utterances, noises, seed)
    cache: dict[str, np.ndarray] = {}
    records: list[MixtureRecord] = []
    for u in utterances:
        speech = load_audio(u.audio_path, TARGET_SAMPLE_RATE)
        base = dict(language=u.language, dataset=u.dataset, split=u.split, part=part,
                    utterance_id=u.utterance_id, speaker_id=u.speaker_id, reference_text=u.reference_text,
                    clean_path=Path(u.audio_path).as_posix(), seed=seed,
                    duration_s=len(speech) / TARGET_SAMPLE_RATE)
        records.append(MixtureRecord(mixture_id=f"{u.utterance_id}__clean", condition="clean", snr_db=None,
                                     mixture_path=base["clean_path"], **base))
        nf = assignment[u.utterance_id]
        if nf.path not in cache:
            cache[nf.path] = load_audio(nf.path, TARGET_SAMPLE_RATE)
        seg, offset, looped = noise_segment(cache[nf.path], len(speech), utterance_rng(seed, u.utterance_id, 1))
        for snr in snrs_db:
            res = mix_at_snr(speech, seg, float(snr), peak_limit)
            if abs(res.achieved_snr_db - snr) > snr_tolerance_db:
                raise MixingError(f"{u.utterance_id}: achieved SNR {res.achieved_snr_db:.3f} != {snr}")
            cond = condition_name(snr)
            path = save_audio(out_dir / f"{u.utterance_id}__{cond}.wav", res.noisy)
            records.append(MixtureRecord(
                mixture_id=f"{u.utterance_id}__{cond}", condition=cond, snr_db=float(snr),
                mixture_path=path.as_posix(), noise_id=nf.noise_id, noise_category=nf.category,
                noise_path=nf.path, noise_offset_samples=offset, noise_looped=looped,
                noise_gain=res.noise_gain, clip_scale=res.clip_scale,
                achieved_snr_db=res.achieved_snr_db, peak=res.peak, **base))
    return records


def write_mixture_manifest(records: list[MixtureRecord], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MIXTURE_FIELDS)
        w.writeheader()
        for r in records:
            w.writerow(asdict(r))
    return path


def read_mixture_manifest(path: str | Path) -> list[dict]:
    from src.paths import resolve_data_path
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Mixture manifest not found: {path}. Run scripts/make_mixtures.py")
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["snr_db"] = float(r["snr_db"]) if r["snr_db"] not in ("", None) else None
        for k in ("clean_path", "mixture_path", "noise_path"):
            if k in r:
                r[k] = resolve_data_path(r[k])
    return rows
