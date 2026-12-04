"""Resampling-only control: 16 kHz -> 48 kHz -> 16 kHz with no enhancement.

Uses exactly the same resampler (``src.audio_io.resample``) as the DeepFilterNet2 path,
so any WER change caused by resampling alone can be separated from enhancement.
"""
from __future__ import annotations

from ..audio_io import RESAMPLE_TYPE, resample
from .base import SR, Enhancer


class ResampleControl(Enhancer):
    name = "resample_control"

    def __init__(self, intermediate_sr: int = 48_000):
        self.intermediate_sr = int(intermediate_sr)

    def enhance(self, audio, sr=SR):
        x = self._check_input(audio, sr)
        up = resample(x, sr, self.intermediate_sr)
        return self._match_length(resample(up, self.intermediate_sr, sr), len(x))

    def describe(self):
        return {"method": self.name, "intermediate_sr": self.intermediate_sr, "resampler": RESAMPLE_TYPE}
