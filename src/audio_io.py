"""Audio loading, saving and resampling shared by all ClearSpeech pipelines.

Audio is handled as mono float32 at 16 kHz (Whisper's rate). Loading uses
``soundfile`` (WAV/FLAC/MP3/OGG via libsndfile), so invalid files raise a clear
:class:`AudioLoadError` instead of failing deep inside a model.
"""
from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

TARGET_SAMPLE_RATE = 16_000
# WAV is the project format; FLAC (LibriSpeech) and MP3 (Common Voice) are accepted for raw corpora.
SUPPORTED_EXTENSIONS = (".wav", ".flac", ".mp3", ".ogg")
# One resampler everywhere (DeepFilterNet path and resampling-only control use the same one).
RESAMPLE_TYPE = "soxr_hq"


class AudioLoadError(Exception):
    """Raised when an audio file is missing, unsupported, unreadable or empty."""


def resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio.astype(np.float32, copy=False)
    out = librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr, res_type=RESAMPLE_TYPE)
    return np.ascontiguousarray(out, dtype=np.float32)


def load_audio(path: str | Path, target_sr: int | None = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Load ``path`` as mono float32 in [-1, 1], resampled to ``target_sr`` (None = keep)."""
    audio, sr = load_audio_with_sr(path)
    if target_sr is not None:
        audio = resample(audio, sr, target_sr)
    return audio


def load_audio_with_sr(path: str | Path) -> tuple[np.ndarray, int]:
    path = Path(path)
    if not path.exists():
        raise AudioLoadError(f"File not found: {path}")
    if not path.is_file():
        raise AudioLoadError(f"Not a file: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise AudioLoadError(
            f"Unsupported audio format '{path.suffix}' for {path}; expected one of {SUPPORTED_EXTENSIONS}"
        )
    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as exc:  # LibsndfileError / RuntimeError subclasses
        raise AudioLoadError(f"Could not decode {path}: {exc}") from exc
    audio = audio.mean(axis=1)
    if audio.size == 0:
        raise AudioLoadError(f"Audio file contains no samples: {path}")
    if not np.all(np.isfinite(audio)):
        raise AudioLoadError(f"Audio file contains NaN/Inf samples: {path}")
    return np.ascontiguousarray(audio, dtype=np.float32), int(sr)


def save_audio(path: str | Path, audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> Path:
    """Write float audio as 32-bit float WAV (no quantisation/clipping introduced by saving)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(audio, dtype=np.float32), sr, subtype="FLOAT")
    return path


def audio_info(path: str | Path) -> dict:
    info = sf.info(str(path))
    return {"sample_rate": int(info.samplerate), "duration_s": float(info.duration), "channels": info.channels}


def duration_seconds(audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> float:
    return float(len(audio)) / float(sr)
