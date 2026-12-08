"""Language-routed ASR for the web app and the Gradio demo.

English -> Whisper Small (frozen, the recognizer every result table was measured with).
Arabic  -> ECHO C-T (Whisper Large-v3 Turbo + our Egyptian Arabic LoRA adapter).

Each backend is built lazily, the first time its language is requested. The GPU has 4 GB, so when
``exclusive_gpu`` is true the other recognizer is unloaded before a backend is (re)built, and only
one ASR model sits on the GPU at a time. The experiment runner does NOT use this router: it keeps
Whisper Small for both languages so the published tables stay reproducible.
"""
from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Callable

import numpy as np
import torch

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]


class LanguageRoutedTranscriber:
    def __init__(self, factories: dict[str, Callable[[], object]], exclusive_gpu: bool = True):
        self.factories = dict(factories)
        self.exclusive_gpu = exclusive_gpu
        self.loaded: dict[str, object] = {}

    def backend_name(self, language: str) -> str:
        if language not in self.factories:
            raise ValueError(f"No ASR backend for language '{language}'")
        return language

    def get(self, language: str):
        key = self.backend_name(language)
        if key not in self.loaded:
            if self.exclusive_gpu:
                for other in [k for k in self.loaded if k != key]:
                    self.unload(other)
            logger.info("Loading ASR backend for '%s'", key)
            self.loaded[key] = self.factories[key]()
        return self.loaded[key]

    def unload(self, language: str) -> None:
        model = self.loaded.pop(language, None)
        if model is not None and hasattr(model, "unload"):
            model.unload()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # same interface as WhisperTranscriber / EchoCTTranscriber
    def transcribe_array(self, audio: np.ndarray, audio_path: str = "<array>", language: str | None = None):
        return self.get(language or "en").transcribe_array(audio, audio_path=audio_path, language=language)

    def transcribe_file(self, path, language: str | None = None):
        return self.get(language or "en").transcribe_file(path, language=language)

    def detect_language(self, audio: np.ndarray, language: str | None = None, top_k: int = 3) -> dict:
        """Language ID from the backend already serving this request (no extra model is loaded)."""
        return self.get(language or "en").detect_language(audio, top_k=top_k)

    def window_s(self, language: str) -> float | None:
        """Longest audio the language's backend transcribes (None = no limit)."""
        model = self.loaded.get(language)
        if model is not None:
            return getattr(model, "window_s", None)
        return 30.0 if language == "ar" else None

    def describe(self) -> dict:
        return {lang: (m.describe() if hasattr(m, "describe") else str(m)) for lang, m in self.loaded.items()}


def build_app_transcriber(cfg: dict) -> LanguageRoutedTranscriber:
    """English -> Whisper Small, Arabic -> ECHO C-T (when its adapter is present), as set in the config."""
    from .echo_ct import EchoCTTranscriber, adapter_available
    from .experiment import build_transcriber

    app_asr = cfg.get("app_asr", {})
    factories: dict[str, Callable[[], object]] = {"en": lambda: build_transcriber(cfg)}
    ar_backend = app_asr.get("ar", "echo_ct")
    if ar_backend == "echo_ct":
        e = cfg.get("echo_ct", {})
        adapter = Path(e.get("adapter_dir", "models/echo_ct/adapter"))
        adapter = adapter if adapter.is_absolute() else ROOT / adapter
        if not adapter_available(adapter):
            raise FileNotFoundError(f"ECHO C-T adapter missing in {adapter}: Arabic needs it in the app")
        factories["ar"] = lambda: EchoCTTranscriber(adapter_dir=adapter, base=e.get("base_model"),
                                                    revision=e.get("revision"), device=e.get("device", "auto"),
                                                    cache_dir=e.get("cache_dir"))
    else:  # whisper_small, kept for comparison only
        factories["ar"] = lambda: build_transcriber(cfg)
    return LanguageRoutedTranscriber(factories, exclusive_gpu=app_asr.get("exclusive_gpu", True))
