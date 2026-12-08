"""ECHO C-T backend (Arabic recognizer of the web app): routing, settings, git-ignore, real-model checks."""
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.asr_router import LanguageRoutedTranscriber
from src.echo_ct import ADAPTER, REVISION, SETTINGS, EchoCTTranscriber, adapter_available, default_cache_dir
from src.whisper_baseline import TranscriptionResult

ROOT = Path(__file__).resolve().parents[1]


def _base_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        hit = try_to_load_from_cache("openai/whisper-large-v3-turbo", "model.safetensors", revision=REVISION,
                                     cache_dir=default_cache_dir())
        return isinstance(hit, str)
    except Exception:
        return False


needs_echo = pytest.mark.skipif(not (adapter_available() and _base_cached()),
                                reason="ECHO C-T adapter or base model not available locally")


# --------------------------------------------------------------------------- no model needed
def test_gitignore_covers_echo_ct():
    """The adapter must never be committed: its README forbids publishing it."""
    for p in ("models/echo_ct/adapter/adapter_model.safetensors", "models/echo_ct/adapter/adapter_config.json",
              "models/echo_ct/anything_else.bin"):
        r = subprocess.run(["git", "check-ignore", "-q", p], cwd=ROOT)
        assert r.returncode == 0, f"{p} is not git-ignored"
    tracked = subprocess.run(["git", "ls-files", "models/echo_ct"], cwd=ROOT, capture_output=True, text=True)
    assert tracked.stdout.strip() == "", "ECHO C-T files are tracked by git"


def test_decoding_settings_match_echo_transcribe_py():
    assert SETTINGS == {"language": "ar", "task": "transcribe", "num_beams": 5, "do_sample": False,
                        "return_timestamps": False}
    assert REVISION == "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"


def test_echo_ct_rejects_non_arabic():
    t = object.__new__(EchoCTTranscriber)  # no model needed to check the language guard
    assert t.decode_options("ar") == SETTINGS
    with pytest.raises(ValueError):
        t.decode_options("en")


class _Fake:
    def __init__(self, name, log):
        self.name, self.log, self.window_s = name, log, (30 if name == "echo" else None)
        log.append(f"load {name}")

    def transcribe_array(self, audio, audio_path="<array>", language=None):
        return TranscriptionResult(audio_path=audio_path, text=f"{self.name}:{language}", inference_time_s=0.0)

    def detect_language(self, audio, top_k=3):
        return {"language": "ar" if self.name == "echo" else "en", "probability": 0.9}

    def unload(self):
        self.log.append(f"unload {self.name}")


def test_router_sends_english_to_whisper_small_and_arabic_to_echo_ct():
    log = []
    r = LanguageRoutedTranscriber({"en": lambda: _Fake("small", log), "ar": lambda: _Fake("echo", log)})
    audio = np.zeros(16000, dtype=np.float32)
    assert log == []  # lazy: nothing loaded before the first request
    assert r.transcribe_array(audio, language="en").text == "small:en"
    assert r.transcribe_array(audio, language="ar").text == "echo:ar"
    # exclusive GPU: Whisper Small is unloaded before ECHO C-T loads, and vice versa
    assert log == ["load small", "unload small", "load echo"]
    assert r.detect_language(audio, language="ar")["language"] == "ar"
    assert r.window_s("ar") == 30 and r.window_s("en") is None
    with pytest.raises(ValueError):
        r.transcribe_array(audio, language="fr")


def test_router_keeps_both_when_not_exclusive():
    log = []
    r = LanguageRoutedTranscriber({"en": lambda: _Fake("small", log), "ar": lambda: _Fake("echo", log)},
                                  exclusive_gpu=False)
    audio = np.zeros(16000, dtype=np.float32)
    r.transcribe_array(audio, language="ar")
    r.transcribe_array(audio, language="en")
    r.transcribe_array(audio, language="ar")
    assert log == ["load echo", "load small"]


def test_app_warns_when_arabic_audio_exceeds_window(tmp_path):
    from src.app import analyze
    from src.audio_io import save_audio

    log = []
    r = LanguageRoutedTranscriber({"en": lambda: _Fake("small", log), "ar": lambda: _Fake("echo", log)})
    t = np.arange(16000 * 35) / 16000
    path = save_audio(tmp_path / "long.wav", (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32))
    res = analyze(str(path), "ar", use_sg=False, use_df=False, transcriber=r, out_dir=str(tmp_path))
    assert res["rows"][0]["Transcript"] == "echo:ar"
    assert res["warnings"] and res["warnings"][0]["code"] == "asr_window"
    res_en = analyze(str(path), "en", use_sg=False, use_df=False, transcriber=r, out_dir=str(tmp_path))
    assert res_en["warnings"] == []


# --------------------------------------------------------------------------- real model
@pytest.fixture(scope="module")
def echo():
    return EchoCTTranscriber(adapter_dir=ADAPTER)


@pytest.mark.model
@needs_echo
def test_echo_ct_loads_merged_fp16(echo):
    import torch

    assert echo.model is not None
    if torch.cuda.is_available():
        assert echo.device == "cuda" and next(echo.model.parameters()).dtype == torch.float16
    assert not any("lora" in n for n, _ in echo.model.named_parameters())  # adapter merged


@pytest.mark.model
@needs_echo
def test_echo_ct_transcribes_arabic(echo):
    from src.dataset import read_manifest
    from src.evaluation import score_utterance
    from src.paths import data_root
    from src.text_normalization import get_normalizer

    manifest = data_root() / "manifests" / "v2" / "speech_ar_test.csv"
    if not manifest.is_file():
        pytest.skip("Arabic test manifest missing")
    utt = read_manifest(manifest)[0]
    res = echo.transcribe_file(utt.audio_path, language="ar")
    assert res.ok, res.error
    letters = [c for c in res.text if c.isalpha()]
    assert letters and sum("؀" <= c <= "ۿ" for c in letters) / len(letters) > 0.8
    norm = get_normalizer("ar")
    assert score_utterance(norm(utt.reference_text), norm(res.text)).wer < 0.6
    lid = echo.detect_language(np.zeros(16000 * 2, dtype=np.float32) + 0.0)
    assert set(lid) >= {"language", "probability", "top"}
