"""DeepFilterNet2 (Schröter et al., 2022) pretrained enhancement.

Checkpoint: the official ``DeepFilterNet2`` release of the ``deepfilternet`` package
(downloaded by ``df.enhance.init_df`` from the DeepFilterNet GitHub releases and cached).
The model operates at 48 kHz full-band: input is resampled 16 -> 48 kHz, enhanced,
and resampled 48 -> 16 kHz with the same resampler as the resampling-only control.

Compatibility note: deepfilternet 0.5.6 imports ``df.io`` which requires ``torchaudio``.
No torchaudio build exists for the installed torch (2.14), and inference does not use
``df.io``, so a minimal stand-in module is registered before importing ``df.enhance``.
Its functions raise if ever called.
"""
from __future__ import annotations

import sys
import types

import numpy as np
import torch

from ..audio_io import RESAMPLE_TYPE, resample
from .base import SR, Enhancer

DF_SAMPLE_RATE = 48_000


def _install_df_io_stub() -> None:
    if "df.io" in sys.modules:
        return
    try:
        import torchaudio  # noqa: F401
        return  # real df.io will work
    except ImportError:
        pass
    stub = types.ModuleType("df.io")

    def _unavailable(*_a, **_k):
        raise NotImplementedError("df.io is stubbed in ClearSpeech; use src.audio_io instead")

    stub.load_audio = stub.save_audio = stub.resample = stub.get_test_sample = _unavailable
    sys.modules["df.io"] = stub


class DeepFilterNet2Enhancer(Enhancer):
    name = "deepfilternet2"

    def __init__(self, model: str = "DeepFilterNet2", device: str = "auto", atten_lim_db: float | None = None):
        _install_df_io_stub()
        from df.config import config
        from df.enhance import enhance, init_df

        self._enhance_fn = enhance
        self.model_name = model
        self.atten_lim_db = atten_lim_db
        self.model, self.df_state, _ = init_df(model, log_level="WARNING")
        sr = int(self.df_state.sr())
        if sr != DF_SAMPLE_RATE:
            raise RuntimeError(f"{model} reports sample rate {sr}, expected {DF_SAMPLE_RATE}")
        self.sample_rate = sr
        want_cuda = device in ("auto", "cuda") and torch.cuda.is_available()
        self.device = "cuda" if want_cuda else "cpu"
        if not want_cuda:  # df.enhance consults its own DEVICE setting at call time
            config.set("DEVICE", "cpu", str, section="train")
            self.model = self.model.to("cpu")
        self.uses_cuda = self.device == "cuda"
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        # Warm-up pass so CUDA initialisation is not charged to the first timed recording.
        self.enhance(np.zeros(SR, dtype=np.float32))

    @torch.inference_mode()
    def enhance(self, audio, sr=SR):
        x = self._check_input(audio, sr)
        x48 = resample(x, sr, self.sample_rate)
        y48 = self._enhance_fn(self.model, self.df_state, torch.from_numpy(x48)[None, :],
                               pad=True, atten_lim_db=self.atten_lim_db)
        y48 = y48.squeeze(0).detach().cpu().numpy().astype(np.float32)
        return self._match_length(resample(y48, self.sample_rate, sr), len(x))

    def describe(self):
        import df

        return {"method": self.name, "checkpoint": self.model_name, "model_sample_rate": self.sample_rate,
                "deepfilternet_version": getattr(df, "__version__", "0.5.6"), "device": self.device,
                "atten_lim_db": self.atten_lim_db, "resampler": RESAMPLE_TYPE}
