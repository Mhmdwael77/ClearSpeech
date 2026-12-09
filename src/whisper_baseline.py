"""Pretrained Whisper inference wrapper (no fine-tuning, weights frozen).

Decoding settings are held in a frozen :class:`DecodingConfig` so every
ClearSpeech condition (clean / noisy / enhanced) is decoded identically.
"""
from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import whisper

from .audio_io import AudioLoadError, duration_seconds, load_audio

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DecodingConfig:
    language: str = "en"  # default; experiments pass the language explicitly per call
    task: str = "transcribe"  # explicit: never "translate", no task auto-detection
    temperature: float = 0.0  # single value -> deterministic decoding, no temperature fallback
    beam_size: int | None = 5
    best_of: int | None = None
    condition_on_previous_text: bool = False
    fp16: bool | None = None  # None -> True on CUDA, False on CPU

    def __post_init__(self):
        if self.task != "transcribe":
            raise ValueError("ClearSpeech baseline only supports task='transcribe'")
        if not isinstance(self.temperature, (int, float)):
            raise ValueError("temperature must be a single number to keep decoding fixed")


@dataclass
class TranscriptionResult:
    audio_path: str
    text: str = ""
    inference_time_s: float = float("nan")
    audio_duration_s: float = float("nan")
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def resolve_device(preference: str = "auto") -> str:
    """Map 'auto' | 'cuda' | 'cpu' to an available device, falling back to CPU."""
    preference = (preference or "auto").lower()
    if preference not in ("auto", "cuda", "cpu"):
        raise ValueError(f"device must be 'auto', 'cuda' or 'cpu', got '{preference}'")
    if preference == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if preference == "cuda":
        logger.warning("CUDA requested but not available; falling back to CPU.")
    return "cpu"


class WhisperTranscriber:
    """Loads a pretrained Whisper checkpoint once and transcribes audio files."""

    # Web-app hooks (src/asr_guard.py). Experiments never pass ``overrides``, so their decoding is unchanged.
    supports_overrides = True

    def __init__(
        self,
        model_name: str = "small",
        device: str = "auto",
        decoding: DecodingConfig | None = None,
        download_root: str | None = None,
        warmup: bool = True,
    ):
        self.model_name = model_name
        self.device = resolve_device(device)
        self.decoding = decoding or DecodingConfig()
        self.fp16 = self.decoding.fp16 if self.decoding.fp16 is not None else self.device == "cuda"
        if self.fp16 and self.device == "cpu":
            logger.warning("fp16 is not supported on CPU; using fp32.")
            self.fp16 = False

        logger.info("Loading Whisper '%s' on %s (fp16=%s)", model_name, self.device, self.fp16)
        self.model = whisper.load_model(model_name, device=self.device, download_root=download_root)
        self.model.eval()
        for p in self.model.parameters():  # pretrained weights are never updated
            p.requires_grad_(False)

        if warmup:
            # One short pass so CUDA kernel/cuDNN initialisation is not charged to the first file.
            self._transcribe_array(np.zeros(16_000, dtype=np.float32))

    # ------------------------------------------------------------------ #
    def decode_options(self, language: str | None = None) -> dict:
        d = self.decoding
        language = language or d.language
        if language not in whisper.tokenizer.LANGUAGES:
            raise ValueError(f"Unsupported Whisper language code '{language}'")
        opts = {
            "language": language,
            "task": d.task,
            "temperature": float(d.temperature),
            "condition_on_previous_text": d.condition_on_previous_text,
            "fp16": self.fp16,
            "verbose": None,
        }
        if d.beam_size is not None:
            opts["beam_size"] = d.beam_size
        if d.best_of is not None:
            opts["best_of"] = d.best_of
        return opts

    @torch.inference_mode()
    def detect_language(self, audio: np.ndarray, top_k: int = 3) -> dict:
        """Whisper's spoken-language identification on the first 30 s (used only for UI warnings)."""
        x = whisper.pad_or_trim(torch.from_numpy(np.asarray(audio, dtype=np.float32)))
        mel = whisper.log_mel_spectrogram(x, n_mels=self.model.dims.n_mels).to(self.device)
        if self.fp16:
            mel = mel.half()
        _, probs = self.model.detect_language(mel)
        top = sorted(probs.items(), key=lambda kv: -kv[1])[:top_k]
        return {"language": top[0][0], "probability": float(top[0][1]),
                "top": [{"language": k, "probability": float(v)} for k, v in top]}

    def checkpoint_info(self) -> dict:
        url = whisper._MODELS.get(self.model_name, "")
        sha = url.split("/")[-2] if url else ""
        return {"checkpoint": self.model_name, "checkpoint_url": url, "checkpoint_sha256": sha}

    def _sync(self) -> None:
        if self.device == "cuda":
            torch.cuda.synchronize()

    def cap_options(self, max_tokens: int, language: str | None = None) -> dict:
        """Web app: cap tokens per 30 s window (``sample_len``)."""
        return {"sample_len": int(max_tokens)}

    def retry_schedule(self, max_tokens: int, language: str | None = None) -> list[dict]:
        """Web app, after a repetition loop: one retry with openai-whisper's temperature fallback."""
        from .asr_guard import COMPRESSION_RATIO_THRESHOLD, RETRY_TEMPERATURES
        return [{"temperature": RETRY_TEMPERATURES, "condition_on_previous_text": False,
                 "compression_ratio_threshold": COMPRESSION_RATIO_THRESHOLD, "sample_len": int(max_tokens),
                 "seed": 0}]

    @torch.inference_mode()
    def _transcribe_array(self, audio: np.ndarray, language: str | None = None,
                          overrides: dict | None = None) -> str:
        # whisper.transcribe handles any duration: <30 s is padded, >30 s uses a sliding window.
        opts = self.decode_options(language)
        if overrides:
            overrides = dict(overrides)
            seed = overrides.pop("seed", None)
            if seed is not None:  # sampled retries stay repeatable
                torch.manual_seed(seed)
            opts.update(overrides)
            if not isinstance(opts["temperature"], (int, float)) or opts["temperature"] > 0:
                opts.pop("beam_size", None)  # sampling at T > 0; openai-whisper drops beams there too
        result = self.model.transcribe(audio, **opts)
        return result["text"].strip()

    def transcribe_array(self, audio: np.ndarray, audio_path: str = "<array>",
                         language: str | None = None, overrides: dict | None = None) -> TranscriptionResult:
        res = TranscriptionResult(audio_path=audio_path, audio_duration_s=duration_seconds(audio))
        try:
            self.decode_options(language)  # validate language before timing
            self._sync()
            start = time.perf_counter()
            text = self._transcribe_array(np.asarray(audio, dtype=np.float32), language, overrides)
            self._sync()
            res.inference_time_s = time.perf_counter() - start
            res.text = text
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            res.error = f"CUDA out of memory: {exc}"
        except Exception as exc:  # keep batch runs alive; error is recorded per file
            res.error = f"{type(exc).__name__}: {exc}"
        if res.error:
            logger.error("Transcription failed for %s: %s", audio_path, res.error)
        return res

    def transcribe_file(self, path: str | Path, language: str | None = None) -> TranscriptionResult:
        """Transcribe one audio file. Never raises for bad input; check ``result.ok``."""
        try:
            audio = load_audio(path)
        except AudioLoadError as exc:
            logger.error("%s", exc)
            return TranscriptionResult(audio_path=str(path), error=f"AudioLoadError: {exc}")
        return self.transcribe_array(audio, audio_path=str(path), language=language)

    def describe(self) -> dict:
        return {
            "model_name": self.model_name,
            **self.checkpoint_info(),
            "device": self.device,
            "gpu_name": torch.cuda.get_device_name(0) if self.device == "cuda" else None,
            "fp16": self.fp16,
            "decoding": asdict(self.decoding),
            "whisper_version": whisper.__version__,
            "torch_version": torch.__version__,
        }
