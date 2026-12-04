import numpy as np
import pytest

from src.audio_io import load_audio
from src.enhancement import NoEnhancement, ResampleControl, SpectralGating, build_enhancer, timed_enhance
from src.mixing import measure_snr_db, read_mixture_manifest

from .conftest import EN_MIX, needs_pilot_data

SR = 16000
t = np.arange(SR * 2) / SR
CLEAN = (0.2 * np.sin(2 * np.pi * 300 * t) * (np.sin(2 * np.pi * 1.5 * t) > 0)).astype(np.float32)
NOISY = (CLEAN + 0.05 * np.random.default_rng(0).standard_normal(len(t))).astype(np.float32)


def test_no_enhancement_is_identity_copy():
    out = NoEnhancement().enhance(NOISY)
    assert np.array_equal(out, NOISY) and out is not NOISY


@pytest.mark.parametrize("stationary", [False, True])
def test_spectral_gating_reduces_noise_and_keeps_length(stationary):
    x = NOISY.copy()
    out = SpectralGating(stationary=stationary, prop_decrease=1.0).enhance(x)
    assert out.shape == x.shape and out.dtype == np.float32 and np.all(np.isfinite(out))
    assert np.array_equal(x, NOISY)  # input preserved
    gaps = CLEAN == 0  # noise-only regions: gating must attenuate them
    assert np.mean(out[gaps] ** 2) < 0.5 * np.mean(NOISY[gaps] ** 2)


def test_spectral_gating_param_validation():
    with pytest.raises(ValueError):
        SpectralGating(prop_decrease=1.5)
    with pytest.raises(TypeError):
        SpectralGating(unknown=1)


def test_resample_control_is_near_transparent_in_band():
    out = ResampleControl(48000).enhance(CLEAN)
    assert out.shape == CLEAN.shape
    # mid-band content survives the 16k->48k->16k round trip almost unchanged
    inner = slice(100, -100)  # ignore filter edge effects
    assert measure_snr_db(CLEAN[inner], out[inner] - CLEAN[inner]) > 40


def test_resample_control_is_not_assumed_lossless():
    # Broadband (white) noise loses some energy near Nyquist in the anti-aliasing filters;
    # this is exactly why the control condition exists.
    out = ResampleControl(48000).enhance(NOISY)
    assert 10 < measure_snr_db(NOISY, out - NOISY) < 60


def test_enhancers_reject_wrong_rate_and_empty():
    with pytest.raises(ValueError):
        ResampleControl().enhance(NOISY, sr=8000)
    with pytest.raises(ValueError):
        NoEnhancement().enhance(np.zeros(0, np.float32))
    with pytest.raises(ValueError):
        build_enhancer("wiener")


def test_timed_enhance_reports_time():
    out, secs = timed_enhance(SpectralGating(), NOISY)
    assert secs > 0 and len(out) == len(NOISY)


@pytest.mark.model
def test_deepfilternet2_basic(dfnet):
    assert dfnet.sample_rate == 48000
    d = dfnet.describe()
    assert d["checkpoint"] == "DeepFilterNet2" and d["model_sample_rate"] == 48000
    x = NOISY.copy()
    out, secs = timed_enhance(dfnet, x)
    assert out.shape == x.shape and np.all(np.isfinite(out)) and secs > 0
    assert np.array_equal(x, NOISY)


@pytest.mark.model
@needs_pilot_data
def test_deepfilternet2_improves_signal_snr_on_real_mixture(dfnet):
    rows = [r for r in read_mixture_manifest(EN_MIX) if r["condition"] == "snr0"][:3]
    gains = []
    for r in rows:
        clean, noisy = load_audio(r["clean_path"]), load_audio(r["mixture_path"])
        clean = clean * float(r["clip_scale"])  # reference speech as contained in the mixture
        enh = dfnet.enhance(noisy)
        gains.append(measure_snr_db(clean, enh - clean) - measure_snr_db(clean, noisy - clean))
    assert np.mean(gains) > 0, gains
