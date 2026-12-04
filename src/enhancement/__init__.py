"""Speech enhancement front-ends. All enhancers map 16 kHz mono float32 -> 16 kHz, same length."""
from __future__ import annotations

from .base import Enhancer, NoEnhancement, timed_enhance
from .resampling import ResampleControl
from .spectral_gating import SpectralGating

OUR_MODELS = ("clearspeech_net", "clearspeech_net_asr", "clearspeech_net_v3", "clearspeech_net_v4")
METHODS = ("none", "spectral_gating", "deepfilternet2", "resample_control") + OUR_MODELS


def build_enhancer(method: str, cfg: dict | None = None, spectral_gating_params: dict | None = None,
                   method_params: dict | None = None) -> Enhancer:
    """Create an enhancer from the ``enhancement`` section of the config."""
    cfg = cfg or {}
    if method == "none":
        return NoEnhancement()
    if method == "spectral_gating":
        return SpectralGating(**(spectral_gating_params or cfg.get("spectral_gating", {}).get("defaults", {})))
    if method == "deepfilternet2":
        from .deepfilternet import DeepFilterNet2Enhancer  # heavy import, only when needed

        d = cfg.get("deepfilternet2", {})
        return DeepFilterNet2Enhancer(model=d.get("model", "DeepFilterNet2"), device=d.get("device", "auto"),
                                      atten_lim_db=d.get("atten_lim_db"))
    if method in OUR_MODELS:
        from .clearspeech_net import ClearSpeechNetEnhancer

        d = cfg.get(method, {})
        floor = (method_params or {}).get("mask_floor", d.get("mask_floor"))
        return ClearSpeechNetEnhancer(checkpoint=d.get("checkpoint", f"models/{method}/best.pt"),
                                      device=d.get("device", "auto"), mask_floor=0.1 if floor is None else floor,
                                      name=method)
    if method == "resample_control":
        return ResampleControl(intermediate_sr=cfg.get("resample_control", {}).get("intermediate_sr", 48000))
    raise ValueError(f"Unknown enhancement method '{method}'. Available: {METHODS}")


__all__ = ["Enhancer", "NoEnhancement", "SpectralGating", "ResampleControl", "build_enhancer",
           "timed_enhance", "METHODS"]
