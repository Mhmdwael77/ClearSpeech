"""ClearSpeechNet - the project's own speech-enhancement model.

A compact mask-based enhancer that works directly at 16 kHz (Whisper's rate, so no
resampling is needed):

    noisy wave -> STFT (n_fft 512, hop 128, Hann) -> log-power, per-utterance normalised
               -> Linear + LayerNorm + PReLU -> 2-layer bidirectional GRU -> Linear -> sigmoid mask
               -> mask (clamped to >= mask_floor) x noisy STFT -> iSTFT (noisy phase) -> enhanced wave

``mask_floor`` limits the maximum suppression (0.1 ~ -20 dB). Strong suppression removes
speech cues that an ASR model needs, so the floor is a tunable knob (selected on dev data).

Training: ``scripts/train_enhancer.py`` (see src/training.py).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .base import SR, Enhancer


class ClearSpeechNet(nn.Module):
    def __init__(self, n_fft: int = 512, hop: int = 128, hidden: int = 192, layers: int = 2):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.n_freq = n_fft // 2 + 1
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.inp = nn.Sequential(nn.Linear(self.n_freq, 256), nn.LayerNorm(256), nn.PReLU())
        self.rnn = nn.GRU(256, hidden, num_layers=layers, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, self.n_freq)
        self.config = {"n_fft": n_fft, "hop": hop, "hidden": hidden, "layers": layers}

    def stft(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stft(x.float(), self.n_fft, self.hop, window=self.window, center=True, return_complex=True)

    def istft(self, spec: torch.Tensor, length: int) -> torch.Tensor:
        return torch.istft(spec, self.n_fft, self.hop, window=self.window, center=True, length=length)

    def estimate_mask(self, spec: torch.Tensor) -> torch.Tensor:
        """spec (B, F, T) complex -> mask (B, F, T) in [0, 1]."""
        feats = torch.log(spec.abs().pow(2) + 1e-8).transpose(1, 2)               # (B, T, F)
        feats = (feats - feats.mean(dim=(1, 2), keepdim=True)) / (feats.std(dim=(1, 2), keepdim=True) + 1e-5)
        h, _ = self.rnn(self.inp(feats))
        return torch.sigmoid(self.out(h)).transpose(1, 2)

    def forward(self, x: torch.Tensor, mask_floor: float = 0.0):
        """x (B, N) float -> (enhanced (B, N), mask, noisy spec)."""
        spec = self.stft(x)
        mask = self.estimate_mask(spec).float()
        if mask_floor > 0:
            mask = mask.clamp(min=mask_floor)
        y = self.istft(spec * mask, length=x.shape[-1])
        return y, mask, spec

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def compressed_spectral_loss(est_spec: torch.Tensor, clean_spec: torch.Tensor, c: float = 0.3,
                             alpha: float = 0.3) -> torch.Tensor:
    """(1-alpha) * compressed-magnitude MSE + alpha * compressed-complex MSE."""
    em, cm = est_spec.abs().clamp_min(1e-8), clean_spec.abs().clamp_min(1e-8)
    emc, cmc = em.pow(c), cm.pow(c)
    mag = (emc - cmc).pow(2).mean()
    cplx = (emc * est_spec / em - cmc * clean_spec / cm).abs().pow(2).mean()
    return (1 - alpha) * mag + alpha * cplx


def si_sdr(est: torch.Tensor, ref: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Scale-invariant SDR in dB, per item. est/ref (B, N)."""
    ref = ref - ref.mean(-1, keepdim=True)
    est = est - est.mean(-1, keepdim=True)
    proj = (est * ref).sum(-1, keepdim=True) / (ref.pow(2).sum(-1, keepdim=True) + eps) * ref
    noise = est - proj
    return 10 * torch.log10(proj.pow(2).sum(-1) / (noise.pow(2).sum(-1) + eps) + eps)


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[ClearSpeechNet, dict]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"ClearSpeechNet checkpoint not found: {path}. Train it with scripts/train_enhancer.py")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = ClearSpeechNet(**ckpt["model_config"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


class ClearSpeechNetEnhancer(Enhancer):
    name = "clearspeech_net"

    def __init__(self, checkpoint: str | Path = "models/clearspeech_net/best.pt", device: str = "auto",
                 mask_floor: float = 0.1, name: str = "clearspeech_net"):
        self.name = name  # clearspeech_net (spectral loss) | clearspeech_net_asr (ASR-aware fine-tune)
        want_cuda = device in ("auto", "cuda") and torch.cuda.is_available()
        self.device = "cuda" if want_cuda else "cpu"
        self.uses_cuda = want_cuda
        self.checkpoint = str(checkpoint)
        self.model, ckpt = load_checkpoint(checkpoint, self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.mask_floor = float(mask_floor)
        self.meta = {k: ckpt.get(k) for k in ("epoch", "val_loss", "val_si_sdr_improvement_db", "trained_at")}
        self.enhance(np.zeros(SR, dtype=np.float32))  # warm-up (CUDA init not charged to timing)

    @torch.inference_mode()
    def enhance(self, audio, sr=SR):
        x = self._check_input(audio, sr)
        y, _, _ = self.model(torch.from_numpy(x).to(self.device)[None], mask_floor=self.mask_floor)
        return self._match_length(y[0].cpu().numpy(), len(x))

    def describe(self):
        return {"method": self.name, "checkpoint": self.checkpoint, "mask_floor": self.mask_floor,
                "parameters": self.model.num_parameters(), "model_config": self.model.config,
                "device": self.device, **{f"ckpt_{k}": v for k, v in self.meta.items()}}
