"""Role- and language-routed ASR for the web app and the Gradio demo.

Baselines (Original, spectral gating, DeepFilterNet2) -> Whisper Small (frozen) in both languages, the
recognizer every result table was measured with.
Ours (ClearSpeechNet) -> English: Whisper Small; Arabic: ClearSpeech ASR (Whisper Large-v3 Turbo + our Egyptian
Arabic LoRA adapter). So in Arabic, "ours" is a full pipeline (ClearSpeechNet + ClearSpeech ASR) and its gain over
the baselines mixes two effects: enhancement and a different recognizer.

Each backend is built lazily, the first time it is requested. The GPU has 4 GB, so when ``exclusive_gpu``
is true the other recognizer is unloaded before a backend is (re)built, and only one ASR model sits on the
GPU at a time. The experiment runner does NOT use this router: it keeps Whisper Small for both languages so
the published tables stay reproducible.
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
ROLES = ("baseline", "ours")


class LanguageRoutedTranscriber:
    """``factories`` maps backend name -> builder. ``routes[role][language]`` names the backend.

    Without ``routes`` the backend name is the language code, for both roles.
    """
    supports_roles = True
    supports_overrides = True  # passed through to backends that support them (src/asr_guard.py)

    def __init__(self, factories: dict[str, Callable[[], object]], exclusive_gpu: bool = True,
                 routes: dict[str, dict[str, str]] | None = None):
        self.factories = dict(factories)
        self.exclusive_gpu = exclusive_gpu
        self.routes = routes or {r: {k: k for k in self.factories} for r in ROLES}
        self.loaded: dict[str, object] = {}

    def backend_name(self, language: str, role: str = "baseline") -> str:
        key = self.routes.get(role, {}).get(language)
        if key not in self.factories:
            raise ValueError(f"No ASR backend for language '{language}' (role '{role}')")
        return key

    def get(self, language: str, role: str = "baseline"):
        key = self.backend_name(language, role)
        if key not in self.loaded:
            if self.exclusive_gpu:
                for other in [k for k in self.loaded if k != key]:
                    self.unload(other)
            logger.info("Loading ASR backend '%s' (%s, %s)", key, language, role)
            self.loaded[key] = self.factories[key]()
        return self.loaded[key]

    def unload(self, key: str) -> None:
        model = self.loaded.pop(key, None)
        if model is not None and hasattr(model, "unload"):
            model.unload()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # same interface as WhisperTranscriber / ClearSpeechASRTranscriber, plus ``role``
    def transcribe_array(self, audio: np.ndarray, audio_path: str = "<array>", language: str | None = None,
                         role: str = "baseline", overrides: dict | None = None):
        backend = self.get(language or "en", role)
        kw = {"overrides": overrides} if overrides and getattr(backend, "supports_overrides", False) else {}
        return backend.transcribe_array(audio, audio_path=audio_path, language=language, **kw)

    def cap_options(self, max_tokens: int, language: str | None = None, role: str = "baseline") -> dict | None:
        backend = self.get(language or "en", role)
        return backend.cap_options(max_tokens, language=language) if hasattr(backend, "cap_options") else None

    def retry_schedule(self, max_tokens: int, language: str | None = None, role: str = "baseline") -> list[dict]:
        backend = self.get(language or "en", role)
        return backend.retry_schedule(max_tokens, language=language) if hasattr(backend, "retry_schedule") else []

    def transcribe_file(self, path, language: str | None = None, role: str = "baseline"):
        return self.get(language or "en", role).transcribe_file(path, language=language)

    def detect_language(self, audio: np.ndarray, language: str | None = None, top_k: int = 3) -> dict:
        """Language ID from a backend already loaded for this language (avoids an extra GPU swap)."""
        language = language or "en"
        candidates = [self.backend_name(language, r) for r in ROLES if language in self.routes.get(r, {})]
        for key in candidates:
            if key in self.loaded:
                return self.loaded[key].detect_language(audio, top_k=top_k)
        return self.get(language, "baseline").detect_language(audio, top_k=top_k)

    def window_s(self, language: str, role: str = "ours") -> float | None:
        """Longest audio this backend transcribes (None = no limit)."""
        key = self.backend_name(language, role)
        model = self.loaded.get(key)
        if model is not None:
            return getattr(model, "window_s", None)
        return 30.0 if key == "clearspeech_asr" else None

    def describe(self) -> dict:
        return {k: (m.describe() if hasattr(m, "describe") else str(m)) for k, m in self.loaded.items()}


def app_routes(cfg: dict) -> dict[str, dict[str, str]]:
    """routes[role][language] -> backend name, from ``app_asr`` in the config."""
    a = cfg.get("app_asr", {})
    base = a.get("baselines", "whisper_small")
    ours = {"en": "whisper_small", "ar": "clearspeech_asr", **a.get("ours", {})}
    return {"baseline": {"en": base, "ar": base}, "ours": ours}


def build_app_transcriber(cfg: dict) -> LanguageRoutedTranscriber:
    """Baselines -> Whisper Small; ours -> Whisper Small (EN) / ClearSpeech ASR (AR), as set in the config."""
    from .clearspeech_asr import ClearSpeechASRTranscriber, adapter_available
    from .experiment import build_transcriber

    routes = app_routes(cfg)
    needed = {b for r in routes.values() for b in r.values()}
    factories: dict[str, Callable[[], object]] = {"whisper_small": lambda: build_transcriber(cfg)}
    if "clearspeech_asr" in needed:
        e = cfg.get("clearspeech_asr", {})
        adapter = Path(e.get("adapter_dir", "models/clearspeech_asr/adapter"))
        adapter = adapter if adapter.is_absolute() else ROOT / adapter
        if not adapter_available(adapter):
            raise FileNotFoundError(f"ClearSpeech ASR adapter missing in {adapter}: Arabic 'ours' needs it in the app")
        factories["clearspeech_asr"] = lambda: ClearSpeechASRTranscriber(adapter_dir=adapter, base=e.get("base_model"),
                                                         revision=e.get("revision"), device=e.get("device", "auto"),
                                                         cache_dir=e.get("cache_dir"))
    return LanguageRoutedTranscriber(factories, exclusive_gpu=cfg.get("app_asr", {}).get("exclusive_gpu", True),
                                     routes=routes)
