"""ClearSpeech ASR backend (Arabic recognizer of the web app): routing, settings, git-ignore, real-model checks."""
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.asr_router import LanguageRoutedTranscriber
from src.clearspeech_asr import ADAPTER, REVISION, SETTINGS, ClearSpeechASRTranscriber, adapter_available, default_cache_dir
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


needs_asr = pytest.mark.skipif(not (adapter_available() and _base_cached()),
                                reason="ClearSpeech ASR adapter or base model not available locally")


# --------------------------------------------------------------------------- no model needed
def test_gitignore_covers_clearspeech_asr():
    """The adapter must never be committed: its README forbids publishing it."""
    for p in ("models/clearspeech_asr/adapter/adapter_model.safetensors", "models/clearspeech_asr/adapter/adapter_config.json",
              "models/clearspeech_asr/anything_else.bin"):
        r = subprocess.run(["git", "check-ignore", "-q", p], cwd=ROOT)
        assert r.returncode == 0, f"{p} is not git-ignored"
    tracked = subprocess.run(["git", "ls-files", "models/clearspeech_asr"], cwd=ROOT, capture_output=True, text=True)
    assert tracked.stdout.strip() == "", "ClearSpeech ASR files are tracked by git"


def test_decoding_settings_match_original_transcribe_py():
    assert SETTINGS == {"language": "ar", "task": "transcribe", "num_beams": 5, "do_sample": False,
                        "return_timestamps": False}
    assert REVISION == "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"


def test_clearspeech_asr_rejects_non_arabic():
    t = object.__new__(ClearSpeechASRTranscriber)  # no model needed to check the language guard
    assert t.decode_options("ar") == SETTINGS
    with pytest.raises(ValueError):
        t.decode_options("en")


class _Fake:
    def __init__(self, name, log):
        self.name, self.log, self.window_s = name, log, (30 if name == "asr" else None)
        log.append(f"load {name}")

    def transcribe_array(self, audio, audio_path="<array>", language=None):
        return TranscriptionResult(audio_path=audio_path, text=f"{self.name}:{language}", inference_time_s=0.0)

    def detect_language(self, audio, top_k=3):
        return {"language": "ar" if self.name == "asr" else "en", "probability": 0.9}

    def unload(self):
        self.log.append(f"unload {self.name}")


ROUTES = {"baseline": {"en": "whisper_small", "ar": "whisper_small"},
          "ours": {"en": "whisper_small", "ar": "clearspeech_asr"}}


def _router(log, exclusive=True):
    return LanguageRoutedTranscriber({"whisper_small": lambda: _Fake("small", log),
                                      "clearspeech_asr": lambda: _Fake("asr", log)},
                                     exclusive_gpu=exclusive, routes=ROUTES)


class _Identity:
    uses_cuda = False

    def enhance(self, audio, sr):
        return audio


def test_app_routes_clearspeech_asr_only_for_ours_in_arabic():
    from src.app import _cfg
    from src.asr_router import app_routes

    assert app_routes(_cfg()) == ROUTES


def test_router_uses_clearspeech_asr_only_for_arabic_ours():
    log = []
    r = _router(log)
    audio = np.zeros(16000, dtype=np.float32)
    assert log == []  # lazy: nothing loaded before the first request
    assert r.transcribe_array(audio, language="en").text == "small:en"
    assert r.transcribe_array(audio, language="en", role="ours").text == "small:en"
    assert r.transcribe_array(audio, language="ar").text == "small:ar"  # Arabic baseline
    assert log == ["load small"]
    assert r.transcribe_array(audio, language="ar", role="ours").text == "asr:ar"
    # exclusive GPU: Whisper Small is unloaded before ClearSpeech ASR loads
    assert log == ["load small", "unload small", "load asr"]
    # language ID reuses the loaded backend instead of swapping again
    assert r.detect_language(audio, language="ar")["language"] == "ar" and log[-1] == "load asr"
    assert r.window_s("ar") == 30 and r.window_s("en") is None and r.window_s("ar", "baseline") is None
    with pytest.raises(ValueError):
        r.transcribe_array(audio, language="fr")


def test_router_keeps_both_when_not_exclusive():
    log = []
    r = _router(log, exclusive=False)
    audio = np.zeros(16000, dtype=np.float32)
    r.transcribe_array(audio, language="ar", role="ours")
    r.transcribe_array(audio, language="ar")
    r.transcribe_array(audio, language="ar", role="ours")
    assert log == ["load asr", "load small"]


def test_app_baselines_whisper_small_ours_clearspeech_asr_and_window_warning(tmp_path):
    from src.app import analyze
    from src.audio_io import save_audio

    log = []
    r = _router(log)
    t = np.arange(16000 * 35) / 16000
    path = save_audio(tmp_path / "long.wav", (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32))
    res = analyze(str(path), "ar", use_sg=True, use_df=False, use_cs=True, transcriber=r,
                  enhancer_factory=lambda m, lang: _Identity(), out_dir=str(tmp_path))
    by = {row["Version"]: row for row in res["rows"]}
    assert by["Original"]["Transcript"] == "small:ar" and by["Original"]["ASR"] == "Whisper Small"
    assert by["Spectral gating"]["Transcript"] == "small:ar"
    assert by["ClearSpeechNet (ours)"]["Transcript"] == "asr:ar" and by["ClearSpeechNet (ours)"]["ASR"] == "ClearSpeech ASR"
    assert log == ["load small", "unload small", "load asr"]  # baselines first: one swap per request
    assert res["asr"] == {"baseline": "Whisper Small", "ours": "ClearSpeech ASR"}
    assert res["warnings"] and res["warnings"][0]["code"] == "asr_window"
    # without ours, ClearSpeech ASR is not used in Arabic and no window warning applies
    res_b = analyze(str(path), "ar", use_sg=False, use_df=False, transcriber=r, out_dir=str(tmp_path))
    assert res_b["rows"][0]["Transcript"] == "small:ar" and res_b["warnings"] == []
    res_en = analyze(str(path), "en", use_sg=False, use_df=False, use_cs=True, transcriber=r,
                     enhancer_factory=lambda m, lang: _Identity(), out_dir=str(tmp_path))
    assert all(row["Transcript"] == "small:en" for row in res_en["rows"]) and res_en["warnings"] == []


# --------------------------------------------------------------------------- real model
@pytest.fixture(scope="module")
def asr():
    return ClearSpeechASRTranscriber(adapter_dir=ADAPTER)


@pytest.mark.model
@needs_asr
def test_clearspeech_asr_loads_merged_fp16(asr):
    import torch

    assert asr.model is not None
    if torch.cuda.is_available():
        assert asr.device == "cuda" and next(asr.model.parameters()).dtype == torch.float16
    assert not any("lora" in n for n, _ in asr.model.named_parameters())  # adapter merged


@pytest.mark.model
@needs_asr
def test_clearspeech_asr_transcribes_arabic(asr):
    from src.dataset import read_manifest
    from src.evaluation import score_utterance
    from src.paths import data_root
    from src.text_normalization import get_normalizer

    manifest = data_root() / "manifests" / "v2" / "speech_ar_test.csv"
    if not manifest.is_file():
        pytest.skip("Arabic test manifest missing")
    utt = read_manifest(manifest)[0]
    res = asr.transcribe_file(utt.audio_path, language="ar")
    assert res.ok, res.error
    letters = [c for c in res.text if c.isalpha()]
    assert letters and sum("؀" <= c <= "ۿ" for c in letters) / len(letters) > 0.8
    norm = get_normalizer("ar")
    assert score_utterance(norm(utt.reference_text), norm(res.text)).wer < 0.6
    lid = asr.detect_language(np.zeros(16000 * 2, dtype=np.float32) + 0.0)
    assert set(lid) >= {"language", "probability", "top"}
