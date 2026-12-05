"""Large-scale trainer (src/training_v2.py): disk streaming sampler and checkpoint resume."""
import json

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from src.dataset import Utterance, write_manifest
from src.noise import NoiseFile, write_noise_manifest
from src.training_v2 import DiskMixtureSampler, train_v2

SR = 16000


def _wav(path, seconds, f=300, noise=False):
    t = np.arange(int(seconds * SR)) / SR
    x = (0.05 * np.random.default_rng(f).standard_normal(len(t)) if noise else 0.2 * np.sin(2 * np.pi * f * t))
    sf.write(path, x.astype(np.float32), SR, format="FLAC" if str(path).endswith(".flac") else "WAV")
    return str(path)


def test_disk_sampler_crops_loops_and_snr(tmp_path):
    speech = {"en": [(_wav(tmp_path / "a.flac", 2.0), 2 * SR)], "ar": [(_wav(tmp_path / "b.wav", 0.5, 500), SR // 2)]}
    noise = [(_wav(tmp_path / "n.flac", 0.7, noise=True), int(0.7 * SR))]  # shorter than a crop -> looped
    smp = DiskMixtureSampler(speech, noise, {"segment_s": 1.0, "snr_range_db": [5, 5], "clean_prob": 0.0}, seed=0)
    for _ in range(6):
        noisy, clean, snr = smp.sample()
        assert noisy.shape == clean.shape == (SR,)
        assert 10 * np.log10(np.sum(clean ** 2) / np.sum((noisy - clean) ** 2)) == __import__("pytest").approx(5, abs=0.05)
    x1, _ = DiskMixtureSampler(speech, noise, {"segment_s": 1.0, "snr_range_db": [0, 10], "clean_prob": 0.1}, 3).batch(4)
    x2, _ = DiskMixtureSampler(speech, noise, {"segment_s": 1.0, "snr_range_db": [0, 10], "clean_prob": 0.1}, 3).batch(4)
    assert torch.equal(x1, x2)


def _cfg(tmp_path, epochs):
    utts = []
    for i, lang in enumerate(["en", "en", "ar", "ar"]):
        p = _wav(tmp_path / f"s{i}.flac", 1.5, 200 + 50 * i)
        utts.append(Utterance(f"u{i}", f"spk{i}", p, "x", language=lang, duration_s=1.5))
    write_manifest(utts, tmp_path / "train_speech_train.csv")
    write_manifest(utts, tmp_path / "train_speech_val.csv")
    noises = [NoiseFile(f"n{i}", "wham", "wham", part, f"wham/n{i}.flac", _wav(tmp_path / f"n{i}.flac", 2.0, i, True), 2.0, SR)
              for i, part in enumerate(["train", "train", "train_val"])]
    write_noise_manifest(noises, tmp_path / "noise_train.csv")
    base = {"segment_s": 0.5, "snr_range_db": [-5, 25], "clean_prob": 0.1, "batch_size": 2, "steps_per_epoch": 3,
            "val_samples": 4, "max_epochs": epochs, "max_minutes": 60, "lr": 1e-3, "weight_decay": 1e-4, "grad_clip": 5.0,
            "model": {"n_fft": 512, "hop": 128, "hidden": 16, "layers": 1}}
    return {"seed": 0, "paths": {"manifests": str(tmp_path)}, "training": base,
            "t_small": {"accum_steps": 2, "log_whisper_distance": False, "manifest_dir": str(tmp_path),
                        "out_dir": str(tmp_path / "model"), "max_epochs": epochs}}


def test_train_v2_resumes_from_last_checkpoint(tmp_path):
    best = train_v2(_cfg(tmp_path, 1), "t_small", log=lambda m: None)
    assert best.is_file() and (tmp_path / "model" / "last.pt").is_file()
    h1 = pd.read_csv(tmp_path / "model" / "history.csv")
    assert h1.epoch.tolist() == [1]
    logs = []
    train_v2(_cfg(tmp_path, 2), "t_small", log=logs.append)  # same out_dir, more epochs -> resume
    h2 = pd.read_csv(tmp_path / "model" / "history.csv")
    assert h2.epoch.tolist() == [1, 2]
    assert any("resumed from" in m for m in logs)
    assert h2.loc[0, "train_loss"] == h1.loc[0, "train_loss"]  # epoch 1 kept, not retrained
    ck = torch.load(tmp_path / "model" / "last.pt", weights_only=False)
    assert ck["epoch"] == 2 and "optimizer" in ck and "sampler_rng" in ck
    summary = json.loads((tmp_path / "model" / "training_summary.json").read_text())
    assert summary["epochs_run"] == 2


def test_disk_sampler_drops_unreadable_files(tmp_path):
    bad = tmp_path / "bad.flac"
    bad.write_bytes(b"fLaC" + b"\x00" * 64)  # corrupt FLAC
    speech = {"en": [(_wav(tmp_path / "a.flac", 2.0), 2 * SR), (str(bad), 2 * SR)]}
    noise = [(str(bad), 2 * SR), (_wav(tmp_path / "n.flac", 1.0, noise=True), SR)]
    smp = DiskMixtureSampler(speech, noise, {"segment_s": 0.5, "snr_range_db": [5, 5], "clean_prob": 0.0}, seed=1)
    for _ in range(10):
        noisy, clean, _ = smp.sample()
        assert noisy.shape == (SR // 2,)
    assert len(smp.noise) == 1 and len(smp.speech["en"]) == 1
