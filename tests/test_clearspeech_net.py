"""Tests for our own enhancement model (ClearSpeechNet) and its training pipeline."""
import numpy as np
import pytest
import torch

from src.enhancement.clearspeech_net import (ClearSpeechNet, ClearSpeechNetEnhancer, compressed_spectral_loss,
                                             load_checkpoint, si_sdr)
from src.training import MixtureSampler

SR = 16000
CFG = {"segment_s": 1.0, "snr_range_db": [0, 0], "clean_prob": 0.0}


def _tone(n=SR, f=300):
    t = np.arange(n) / SR
    return (0.2 * np.sin(2 * np.pi * f * t)).astype(np.float32)


def test_forward_shapes_and_mask_range():
    m = ClearSpeechNet(hidden=32, layers=1)
    x = torch.randn(2, 16000 + 37)  # odd length must be preserved
    y, mask, spec = m(x)
    assert y.shape == x.shape and mask.shape == spec.shape
    assert float(mask.min()) >= 0 and float(mask.max()) <= 1
    _, mask_f, _ = m(x, mask_floor=0.3)
    assert float(mask_f.min()) >= 0.3 - 1e-6


def test_identity_mask_reconstructs_input():
    m = ClearSpeechNet(hidden=32, layers=1)
    x = torch.randn(1, 8000)
    assert torch.allclose(m.istft(m.stft(x), x.shape[-1]), x, atol=1e-4)


def test_loss_and_si_sdr():
    m = ClearSpeechNet(hidden=32, layers=1)
    s = torch.from_numpy(_tone())[None]
    assert float(compressed_spectral_loss(m.stft(s), m.stft(s))) < 1e-8
    noisy = s + 0.05 * torch.randn_like(s)
    assert float(si_sdr(s, s)[0]) > 60 and float(si_sdr(noisy, s)[0]) < float(si_sdr(s, s)[0])


def test_sampler_snr_and_level():
    speech = {"en": [(_tone(SR * 2) * 32767).astype(np.int16)], "ar": [(_tone(SR * 2, 500) * 32767).astype(np.int16)]}
    noise = [(np.random.default_rng(0).standard_normal(SR * 3) * 3000).astype(np.int16)]
    smp = MixtureSampler(speech, noise, CFG, seed=0)
    noisy, clean, snr = smp.sample()
    assert noisy.shape == clean.shape == (SR,) and snr == 0
    measured = 10 * np.log10(np.sum(clean ** 2) / np.sum((noisy - clean) ** 2))
    assert measured == pytest.approx(0, abs=0.05)
    assert np.max(np.abs(noisy)) <= 0.99 + 1e-6
    a = MixtureSampler(speech, noise, CFG, seed=3).batch(4)
    b = MixtureSampler(speech, noise, CFG, seed=3).batch(4)
    assert torch.equal(a[0], b[0])  # seeded -> reproducible


def test_training_steps_reduce_loss_on_fixed_batch():
    torch.manual_seed(0)
    m = ClearSpeechNet(hidden=48, layers=1)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    s = torch.from_numpy(np.stack([_tone(SR, 300), _tone(SR, 700)]))
    x = s + 0.05 * torch.randn_like(s)
    losses = []
    for _ in range(60):
        spec = m.stft(x)
        loss = compressed_spectral_loss(spec * m.estimate_mask(spec), m.stft(s))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < 0.5 * losses[0]


def test_checkpoint_roundtrip_and_enhancer(tmp_path):
    m = ClearSpeechNet(hidden=32, layers=1)
    path = tmp_path / "best.pt"
    torch.save({"model_config": m.config, "state_dict": m.state_dict(), "epoch": 1, "val_loss": 0.1}, path)
    m2, ckpt = load_checkpoint(path)
    assert ckpt["epoch"] == 1 and m2.config == m.config
    enh = ClearSpeechNetEnhancer(path, device="cpu", mask_floor=0.2)
    x = _tone(SR + 11)
    out = enh.enhance(x)
    assert out.shape == x.shape and out.dtype == np.float32 and np.all(np.isfinite(out))
    assert enh.describe()["mask_floor"] == 0.2 and enh.describe()["parameters"] == m.num_parameters()
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing.pt")
