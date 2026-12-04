import numpy as np
import pytest
import soundfile as sf

from src.dataset import Utterance
from src.mixing import (MixingError, generate_mixtures, measure_snr_db, mix_at_snr, noise_segment,
                        read_mixture_manifest, write_mixture_manifest)
from src.noise import NoiseFile, audit_noise_separation, inventory_from_listing, parse_background_annotations, \
    split_noise

rng = np.random.default_rng(0)
SPEECH = (0.1 * np.sin(2 * np.pi * 220 * np.arange(32000) / 16000)).astype(np.float32)
NOISE = (0.05 * rng.standard_normal(32000)).astype(np.float32)


@pytest.mark.parametrize("snr", [20, 10, 0, -5])
def test_achieved_snr_matches_target(snr):
    res = mix_at_snr(SPEECH, NOISE, snr)
    assert res.achieved_snr_db == pytest.approx(snr, abs=1e-4)
    recovered_noise = res.noisy / res.clip_scale - SPEECH
    assert measure_snr_db(SPEECH, recovered_noise) == pytest.approx(snr, abs=1e-3)


def test_clipping_prevented_and_snr_preserved():
    loud = SPEECH * 9.5  # peak 0.95; noise at 0 dB pushes it over the limit
    res = mix_at_snr(loud, NOISE, 0, peak_limit=0.99)
    assert res.clip_scale < 1.0
    assert np.max(np.abs(res.noisy)) <= 0.99 + 1e-6
    assert res.achieved_snr_db == pytest.approx(0, abs=1e-4)


def test_silent_inputs_rejected():
    with pytest.raises(MixingError):
        mix_at_snr(SPEECH, np.zeros_like(NOISE), 10)
    with pytest.raises(MixingError):
        mix_at_snr(np.zeros_like(SPEECH), NOISE, 10)


def test_noise_segment_offset_and_looping():
    seg, off, looped = noise_segment(np.arange(100, dtype=np.float32), 30, np.random.default_rng(0))
    assert len(seg) == 30 and not looped and seg[0] == off
    seg, _, looped = noise_segment(np.arange(10, dtype=np.float32), 25, np.random.default_rng(0))
    assert len(seg) == 25 and looped


def _setup(tmp_path):
    utts = []
    for i in range(4):
        p = tmp_path / f"u{i}.wav"
        sf.write(p, SPEECH * (1 + i * 0.1), 16000)
        utts.append(Utterance(f"u{i}", f"s{i}", p, f"REF {i}", language="ar", dataset="t", split="dev"))
    noises = []
    for j, cat in enumerate(["background", "other_noise"]):
        p = tmp_path / f"n{j}.wav"
        sf.write(p, (0.05 * np.random.default_rng(j).standard_normal(16000 * 5)).astype(np.float32), 16000)
        noises.append(NoiseFile(f"n{j}", cat, "free-sound", "dev", f"noise/free-sound/n{j}.wav", str(p), 5.0, 16000))
    return utts, noises


def test_generate_mixtures_reproducible_and_complete(tmp_path):
    utts, noises = _setup(tmp_path)
    r1 = generate_mixtures(utts, noises, [20, 10, 0], tmp_path / "m1", "dev", seed=7)
    r2 = generate_mixtures(utts, noises, [20, 10, 0], tmp_path / "m2", "dev", seed=7)
    assert len(r1) == 4 * 4  # clean + 3 SNRs
    key = lambda r: (r.mixture_id, r.noise_id, r.noise_offset_samples, round(r.noise_gain or 0, 9))  # noqa: E731
    assert [key(r) for r in r1] == [key(r) for r in r2]
    for u in utts:  # same noise file and offset at every SNR of an utterance
        noisy = [r for r in r1 if r.utterance_id == u.utterance_id and r.snr_db is not None]
        assert len({(r.noise_id, r.noise_offset_samples) for r in noisy}) == 1
        for r in noisy:
            assert r.achieved_snr_db == pytest.approx(r.snr_db, abs=0.05)
    assert {r.noise_category for r in r1 if r.snr_db is not None} == {"background", "other_noise"}
    back = read_mixture_manifest(write_mixture_manifest(r1, tmp_path / "m.csv"))
    assert back[0]["snr_db"] is None and back[1]["snr_db"] == 20.0
    assert back[0]["reference_text"] == "REF 0"


def test_mixing_refuses_noise_from_other_part(tmp_path):
    utts, noises = _setup(tmp_path)
    test_noise = [NoiseFile(**{**n.__dict__, "part": "test"}) for n in noises]
    with pytest.raises(MixingError):
        generate_mixtures(utts, test_noise, [10], tmp_path / "m", "dev", seed=0)


def test_noise_annotations_split_disjoint():
    ann = "Background noises:\nnoise-free-sound-0001\nnoise-free-sound-0002\n"
    bg = parse_background_annotations(ann)
    assert bg == {"noise-free-sound-0001", "noise-free-sound-0002"}
    listing = {f"noise/free-sound/noise-free-sound-{i:04d}.wav": 32000 * 30 for i in range(1, 9)}
    listing["noise/free-sound/ANNOTATIONS"] = 10
    listing["speech/librivox/speech-librivox-0001.wav"] = 32000 * 30
    inv = inventory_from_listing(listing, bg)
    assert {n.category for n in inv} == {"background", "other_noise", "speech"}
    chosen = split_noise(inv, 1, ["background", "other_noise"], 20.0, seed=0)
    audit = audit_noise_separation(chosen)
    assert audit["passed"] and audit["dev_files"] == 2 and audit["test_files"] == 2
