"""ASR-aware training loss: match frozen Whisper-encoder representations.

For enhanced audio y and clean reference s, both are converted to Whisper's log-Mel input
(same recipe as ``whisper.log_mel_spectrogram``, but differentiable and batched) and passed
through the FROZEN Whisper encoder. The loss is the normalised squared distance between the
hidden states at selected encoder layers:

    L_asr = mean_l  || h_l(y) - h_l(s) ||^2 / || h_l(s) ||^2

Whisper's weights are never updated (requires_grad=False); gradients flow only into the
enhancement model. Short training crops use the first T rows of the positional embedding.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class WhisperFeatureLoss(nn.Module):
    def __init__(self, model_name: str = "small", layers=(4, 8, 12), device: str = "cuda"):
        super().__init__()
        import whisper

        full = whisper.load_model(model_name, device="cpu")
        self.encoder = full.encoder.to(device).eval()
        del full
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        n_blocks = len(self.encoder.blocks)
        self.layers = sorted({l for l in layers if 1 <= l <= n_blocks})
        if not self.layers:
            raise ValueError(f"feature layers must be within 1..{n_blocks}")
        n_mels = self.encoder.conv1.in_channels
        self.register_buffer("mel_filters", whisper.audio.mel_filters(device, n_mels), persistent=False)
        self.register_buffer("window", torch.hann_window(400, device=device), persistent=False)

    def log_mel(self, x: torch.Tensor) -> torch.Tensor:
        """(B, N) 16 kHz -> (B, n_mels, frames), Whisper's normalisation, per item."""
        stft = torch.stft(x.float(), 400, 160, window=self.window, return_complex=True)
        mag = stft[..., :-1].abs() ** 2
        mel = self.mel_filters @ mag
        log = torch.clamp(mel, min=1e-10).log10()
        log = torch.maximum(log, log.amax(dim=(1, 2), keepdim=True) - 8.0)
        return (log + 4.0) / 4.0

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        enc = self.encoder
        h = F.gelu(enc.conv1(self.log_mel(x)))
        h = F.gelu(enc.conv2(h)).permute(0, 2, 1)
        if h.shape[1] > enc.positional_embedding.shape[0]:
            raise ValueError("training crops must be <= 30 s")
        h = h + enc.positional_embedding[: h.shape[1]].to(h.dtype)
        out = []
        for i, block in enumerate(enc.blocks, start=1):
            h = block(h)
            if i in self.layers:
                out.append(h)
            if i >= self.layers[-1]:
                break
        return out

    def forward(self, enhanced: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            target = [t.float() for t in self.features(clean)]
        est = self.features(enhanced)
        losses = [((e.float() - t) ** 2).mean() / (t ** 2).mean().clamp_min(1e-8) for e, t in zip(est, target)]
        return torch.stack(losses).mean()
