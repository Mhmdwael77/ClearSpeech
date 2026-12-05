"""Tests that use the real Whisper Small checkpoint (marked 'model')."""
import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch

from src.paths import resolve_data_path
from src.app import analyze
from src.audio_io import AudioLoadError, load_audio
from src.config import load_config
from src.dataset import read_manifest
from src.evaluation import score_utterance
from src.experiment import run_language_part
from src.text_normalization import get_normalizer
from src.whisper_baseline import DecodingConfig, resolve_device

from .conftest import needs_pilot_data


# ----------------------------------------------------------------------------- device selection (no model)
def test_resolve_device():
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") == ("cuda" if torch.cuda.is_available() else "cpu")
    with pytest.raises(ValueError):
        resolve_device("tpu")


def test_resolve_device_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("cuda") == "cpu" and resolve_device("auto") == "cpu"


def test_decoding_config_rejects_translate():
    with pytest.raises(ValueError):
        DecodingConfig(task="translate")


# ----------------------------------------------------------------------------- real model
def _first(language):
    return read_manifest(resolve_data_path(f"data/manifests/speech_{language}_dev.csv"))[0]


@pytest.mark.model
@needs_pilot_data
@pytest.mark.parametrize("language, max_cer", [("en", 0.10), ("ar", 0.35)])
def test_transcription_per_language(transcriber, language, max_cer):
    u = _first(language)
    res = transcriber.transcribe_file(u.audio_path, language=language)
    norm = get_normalizer(language)
    s = score_utterance(norm(u.reference_text), norm(res.text))
    print(f"\n[{language}] REF: {u.reference_text}\n[{language}] HYP: {res.text}\nWER={s.wer:.3f} CER={s.cer:.3f} "
          f"t={res.inference_time_s:.2f}s")
    assert res.ok and res.text and res.inference_time_s > 0
    assert s.cer < max_cer
    if language == "ar":
        assert any("؀" <= ch <= "ۿ" for ch in res.text)  # Arabic script output


@pytest.mark.model
def test_checkpoint_identity_and_language_validation(transcriber):
    info = transcriber.checkpoint_info()
    assert info["checkpoint"] == "small" and len(info["checkpoint_sha256"]) == 64
    res = transcriber.transcribe_array(np.zeros(16000, np.float32), language="xx")
    assert not res.ok and "Unsupported Whisper language" in res.error


@pytest.mark.model
def test_invalid_files_do_not_crash(transcriber, tmp_path):
    bad = tmp_path / "corrupt.wav"
    bad.write_bytes(b"RIFF....garbage")
    for p in (bad, tmp_path / "missing.wav", tmp_path / "x.txt"):
        res = transcriber.transcribe_file(p, language="en")
        assert not res.ok and "AudioLoadError" in res.error and res.text == ""


@pytest.mark.model
@needs_pilot_data
def test_long_audio_over_30s(transcriber):
    utts = read_manifest(resolve_data_path("data/manifests/speech_en_dev.csv"))[:3]
    audio = np.concatenate([load_audio(u.audio_path) for u in utts] * 2)
    assert len(audio) / 16000 > 30
    res = transcriber.transcribe_array(audio, language="en")
    assert res.ok and len(res.text.split()) > 40


@pytest.mark.model
@needs_pilot_data
def test_cpu_transcription():
    from src.whisper_baseline import WhisperTranscriber

    t = WhisperTranscriber("small", device="cpu", warmup=False)
    assert t.device == "cpu" and t.fp16 is False and next(t.model.parameters()).device.type == "cpu"
    res = t.transcribe_file(_first("en").audio_path, language="en")
    assert res.ok and res.text


@pytest.mark.model
@needs_pilot_data
@pytest.mark.parametrize("language", ["en", "ar"])
def test_experiment_rows_and_csv(transcriber, language, tmp_path):
    cfg = load_config()
    rows = run_language_part(cfg, language, "dev", ["none", "resample_control", "spectral_gating"], transcriber,
                             conditions=["clean", "snr0"], max_utterances=2, audio_out=tmp_path / "enh",
                             show_progress=False)
    df = pd.DataFrame(rows)
    assert (df.status == "ok").all()
    # 2 utts x (clean+snr0) x 3 methods (enhance_clean on)
    assert len(df) == 12
    required = {"language", "dataset", "split", "utterance_id", "speaker_id", "noise_category", "snr_db",
                "method", "reference_text", "predicted_text", "wer", "cer", "processing_time_s",
                "checkpoint", "checkpoint_sha256", "mixture_path", "processed_path", "enhancement_params"}
    assert required <= set(df.columns)
    assert set(df.language) == {language} and set(df.whisper_language) == {language}
    df.to_csv(tmp_path / "out.csv", index=False, encoding="utf-8")
    back = pd.read_csv(tmp_path / "out.csv", keep_default_na=False)
    assert back.reference_text.tolist() == df.reference_text.tolist()
    from pathlib import Path
    enh = df[df.method != "none"]
    assert all(Path(p).is_file() and str(tmp_path.as_posix()) in p for p in enh.processed_path)
    assert (df[df.method == "none"].processed_path == df[df.method == "none"].mixture_path).all()


# ----------------------------------------------------------------------------- Gradio core logic
class _FakeASR:
    def transcribe_array(self, audio, audio_path="", language=None):
        from src.whisper_baseline import TranscriptionResult
        return TranscriptionResult(audio_path, text="hello world", inference_time_s=0.01, audio_duration_s=1.0)


def _fake_factory(method, language):
    from src.enhancement import NoEnhancement
    return NoEnhancement()


def test_app_metrics_only_with_reference(tmp_path):
    p = tmp_path / "a.wav"
    sf.write(p, (0.1 * np.random.default_rng(0).standard_normal(16000)).astype(np.float32), 16000)
    res = analyze(str(p), "en", True, True, "", transcriber=_FakeASR(), enhancer_factory=_fake_factory,
                  out_dir=str(tmp_path))
    assert [r["Version"] for r in res["rows"]] == ["Original", "Spectral gating", "DeepFilterNet2"]
    assert all("WER" not in r for r in res["rows"]) and not res["has_reference"]
    res = analyze(str(p), "en", False, False, "Hello, world!", transcriber=_FakeASR(),
                  enhancer_factory=_fake_factory, out_dir=str(tmp_path))
    assert res["rows"][0]["WER"] == 0.0 and res["rows"][0]["CER"] == 0.0


def test_app_rejects_bad_input(tmp_path):
    with pytest.raises(ValueError):
        analyze(None, "en", transcriber=_FakeASR())
    with pytest.raises(ValueError):
        analyze("x.wav", "fr", transcriber=_FakeASR())
    silent = tmp_path / "s.wav"
    sf.write(silent, np.zeros(16000, np.float32), 16000)
    with pytest.raises(AudioLoadError):
        analyze(str(silent), "en", transcriber=_FakeASR(), enhancer_factory=_fake_factory)


@pytest.mark.model
@needs_pilot_data
def test_app_end_to_end_arabic(transcriber, dfnet, tmp_path):
    u = _first("ar")
    factory = lambda m, lang: dfnet if m == "deepfilternet2" else __import__(  # noqa: E731
        "src.enhancement", fromlist=["SpectralGating"]).SpectralGating()
    res = analyze(str(u.audio_path), "ar", True, True, u.reference_text, transcriber=transcriber,
                  enhancer_factory=factory, out_dir=str(tmp_path))
    assert len(res["rows"]) == 3 and all("WER" in r for r in res["rows"])
    assert (tmp_path / "deepfilternet2.wav").is_file() and (tmp_path / "spectral_gating.wav").is_file()
