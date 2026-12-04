from __future__ import annotations

import time
from abc import ABC, abstractmethod

import numpy as np

SR = 16_000


class Enhancer(ABC):
    name: str = "base"
    uses_cuda: bool = False

    @abstractmethod
    def enhance(self, audio: np.ndarray, sr: int = SR) -> np.ndarray:
        """Return processed audio at ``sr`` with the same number of samples. Input is never modified."""

    def describe(self) -> dict:
        return {"method": self.name}

    @staticmethod
    def _check_input(audio: np.ndarray, sr: int) -> np.ndarray:
        if sr != SR:
            raise ValueError(f"Enhancers expect {SR} Hz input, got {sr}")
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1 or audio.size == 0:
            raise ValueError("Enhancers expect non-empty mono audio")
        return audio

    @staticmethod
    def _match_length(out: np.ndarray, n: int) -> np.ndarray:
        out = np.asarray(out, dtype=np.float32).reshape(-1)
        if len(out) >= n:
            return out[:n]
        return np.pad(out, (0, n - len(out)))


class NoEnhancement(Enhancer):
    name = "none"

    def enhance(self, audio, sr=SR):
        return self._check_input(audio, sr).copy()


def timed_enhance(enhancer: Enhancer, audio: np.ndarray, sr: int = SR) -> tuple[np.ndarray, float]:
    """Run ``enhancer`` and return (output, wall-clock seconds) with CUDA synchronisation."""
    sync = None
    if enhancer.uses_cuda:
        import torch

        sync = torch.cuda.synchronize if torch.cuda.is_available() else None
    if sync:
        sync()
    t0 = time.perf_counter()
    out = enhancer.enhance(audio, sr)
    if sync:
        sync()
    return out, time.perf_counter() - t0
