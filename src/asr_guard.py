"""Repetition-loop guard for the web app's ASR (web app and Gradio demo ONLY).

Whisper-family decoders sometimes fall into a hallucination loop: the same word or phrase is emitted
dozens of times ("الهواري الهواري الهواري ..."), and decoding takes many times longer than normal.
This module:

1. caps generation length relative to the audio duration (real speech is 5-7 Whisper tokens/s on our
   dev references; the cap allows 10 tokens/s + 20, at most 224 per 30 s window);
2. detects loops after decoding: gzip/zlib compression ratio > 2.4 (as openai-whisper does) or the same
   word / n-gram repeated more than 5 times in a row;
3. on a loop, retries once with temperature fallback (0.2, 0.4, ...) and loop-breaking settings
   (``condition_on_previous_text=False`` for openai-whisper, ``no_repeat_ngram_size=3`` for Hugging Face
   models), and returns the retry flagged as a retry.

The experiment runner never calls this: published tables keep the fixed decoding in their configs.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

import numpy as np

COMPRESSION_RATIO_THRESHOLD = 2.4  # openai-whisper's default
MAX_REPEATS = 5  # more consecutive repeats than this = loop
MAX_NGRAM = 4
TOKENS_PER_S, TOKEN_HEADROOM, MAX_TOKENS = 10, 20, 224
WINDOW_S = 30.0
RETRY_TEMPERATURES = (0.2, 0.4, 0.6, 0.8, 1.0)
RATE = 16000


def compression_ratio(text: str) -> float:
    """openai-whisper's measure: bytes / zlib-compressed bytes (repetitive text compresses well)."""
    data = text.encode("utf-8")
    return len(data) / len(zlib.compress(data)) if data else 0.0


def longest_repeat(text: str, max_n: int = MAX_NGRAM) -> tuple[int, str]:
    """Longest run of the same word n-gram (n = 1..max_n) repeated back to back: (count, n-gram)."""
    words = text.split()
    best, phrase = 1 if words else 0, words[0] if words else ""
    for n in range(1, max_n + 1):
        for start in range(n):  # every alignment of the n-gram grid
            run, prev = 0, None
            for i in range(start, len(words) - n + 1, n):
                gram = tuple(words[i:i + n])
                run = run + 1 if gram == prev else 1
                prev = gram
                if run > best:
                    best, phrase = run, " ".join(gram)
    return best, phrase


@dataclass
class LoopCheck:
    looped: bool
    compression_ratio: float
    max_repeats: int
    repeated: str

    def as_dict(self) -> dict:
        return {"looped": self.looped, "compression_ratio": round(self.compression_ratio, 2),
                "max_repeats": self.max_repeats, "repeated": self.repeated}


def check_loop(text: str) -> LoopCheck:
    ratio = compression_ratio(text)
    count, phrase = longest_repeat(text)
    return LoopCheck(ratio > COMPRESSION_RATIO_THRESHOLD or count > MAX_REPEATS, ratio, count, phrase)


def max_tokens_for(duration_s: float) -> int:
    """Generation cap per decoding window, from the audio duration (a 12 s clip gets 140 tokens)."""
    d = min(max(float(duration_s), 0.0), WINDOW_S)
    return int(min(MAX_TOKENS, math.ceil(TOKENS_PER_S * d) + TOKEN_HEADROOM))


def _call(backend, audio, audio_path, language, overrides, role_kw):
    if getattr(backend, "supports_overrides", False):
        return backend.transcribe_array(audio, audio_path=audio_path, language=language, overrides=overrides,
                                        **role_kw)
    return backend.transcribe_array(audio, audio_path=audio_path, language=language, **role_kw)


def guarded_transcribe(backend, audio: np.ndarray, audio_path: str = "<array>", language: str | None = None,
                       role: str | None = None):
    """Transcribe with a length cap; on a repetition loop, retry once with temperature fallback.

    Returns the backend's TranscriptionResult with three extra attributes: ``loop`` (check of the first
    pass), ``retried`` (bool) and ``first_pass_text`` (the looped text when a retry was used).
    """
    role_kw = {"role": role} if role is not None else {}
    cap = max_tokens_for(len(audio) / RATE)
    first = _call(backend, audio, audio_path, language, backend.cap_options(cap, language=language, **role_kw)
                  if getattr(backend, "supports_overrides", False) else None, role_kw)
    first.loop, first.retried, first.first_pass_text, first.retry_loop = None, False, None, None
    if not first.ok:
        return first
    first.loop = check_loop(first.text)
    if not first.loop.looped or not getattr(backend, "supports_overrides", False):
        return first

    best, best_check, spent = None, None, 0.0
    for opts in backend.retry_schedule(cap, language=language, **role_kw):
        res = _call(backend, audio, audio_path, language, opts, role_kw)
        if not res.ok:
            continue
        spent += res.inference_time_s
        chk = check_loop(res.text)
        if best is None or (best_check.looped and not chk.looped) or \
                (chk.looped == best_check.looped and chk.compression_ratio < best_check.compression_ratio):
            best, best_check = res, chk
        if not chk.looped:
            break
    if best is None:  # every retry failed: keep the first pass, flagged
        return first
    best.inference_time_s = first.inference_time_s + spent
    best.loop, best.retried, best.first_pass_text, best.retry_loop = first.loop, True, first.text, best_check
    return best
