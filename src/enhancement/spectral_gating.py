"""Spectral gating (noisereduce, Sainburg et al.) with configurable suppression settings.

The noise profile is estimated from the noisy signal itself (no oracle noise is used).
Settings must be tuned on development data only (scripts/tune_spectral_gating.py).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import noisereduce as nr

from .base import SR, Enhancer


@dataclass(frozen=True)
class SpectralGatingParams:
    stationary: bool = False
    prop_decrease: float = 1.0
    n_fft: int = 512
    time_constant_s: float = 2.0
    freq_mask_smooth_hz: float = 500
    time_mask_smooth_ms: float = 50
    n_std_thresh_stationary: float = 1.5
    thresh_n_mult_nonstationary: float = 2.0

    def __post_init__(self):
        if not 0.0 <= self.prop_decrease <= 1.0:
            raise ValueError("prop_decrease must be in [0, 1]")


class SpectralGating(Enhancer):
    name = "spectral_gating"

    def __init__(self, **params):
        self.params = SpectralGatingParams(**params)

    def enhance(self, audio, sr=SR):
        x = self._check_input(audio, sr)
        p = self.params
        out = nr.reduce_noise(
            y=x.copy(), sr=sr, stationary=p.stationary, prop_decrease=p.prop_decrease, n_fft=p.n_fft,
            time_constant_s=p.time_constant_s, freq_mask_smooth_hz=p.freq_mask_smooth_hz,
            time_mask_smooth_ms=p.time_mask_smooth_ms, n_std_thresh_stationary=p.n_std_thresh_stationary,
            thresh_n_mult_nonstationary=p.thresh_n_mult_nonstationary, use_tqdm=False, n_jobs=1,
        )
        return self._match_length(out, len(x))

    def describe(self):
        return {"method": self.name, "library": f"noisereduce {nr.__version__ if hasattr(nr, '__version__') else ''}".strip(),
                **asdict(self.params)}
