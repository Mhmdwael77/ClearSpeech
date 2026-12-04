"""Web API tests (fake ASR / enhancers, no model downloads)."""
import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from src.api import create_app, word_alignment
from src.config import load_config
from src.enhancement import NoEnhancement
from src.whisper_baseline import TranscriptionResult


class FakeASR:
    def transcribe_array(self, audio, audio_path="", language=None):
        return TranscriptionResult(audio_path, text="the cat sat down", inference_time_s=0.01, audio_duration_s=1.0)

    def checkpoint_info(self):
        return {"checkpoint": "small"}


@pytest.fixture()
def client(tmp_path):
    app = create_app(load_config(), transcriber=FakeASR(), enhancer_factory=lambda m, lang: NoEnhancement(),
                     jobs_dir=tmp_path / "jobs")
    return TestClient(app)


def _wav_bytes(silent=False):
    buf = io.BytesIO()
    x = np.zeros(16000, np.float32) if silent else (0.1 * np.random.default_rng(0).standard_normal(16000)).astype(np.float32)
    sf.write(buf, x, 16000, format="WAV")
    return buf.getvalue()


def test_word_alignment_ops():
    ops = word_alignment("the cat sat", "the bat sat down")
    assert [o["op"] for o in ops] == ["equal", "substitute", "equal", "insert"]
    assert ops[1] == {"op": "substitute", "ref": ["cat"], "hyp": ["bat"]}
    assert word_alignment("a b", "") == [{"op": "delete", "ref": ["a", "b"], "hyp": []}]
    assert word_alignment("", "") == []


def test_transcribe_without_reference_has_no_metrics(client):
    r = client.post("/api/transcribe", files={"file": ("a.wav", _wav_bytes(), "audio/wav")},
                    data={"language": "en", "spectral_gating": "true", "deepfilternet2": "true", "reference": ""})
    assert r.status_code == 200, r.text
    body = r.json()
    assert [v["key"] for v in body["versions"]] == ["original", "spectral_gating", "deepfilternet2"]
    assert not body["has_reference"] and all("wer" not in v for v in body["versions"])
    for v in body["versions"]:  # every version's audio is served
        a = client.get(v["audio_url"])
        assert a.status_code == 200 and len(a.content) > 1000


def test_transcribe_with_reference_returns_metrics_and_alignment(client):
    r = client.post("/api/transcribe", files={"file": ("a.wav", _wav_bytes(), "audio/wav")},
                    data={"language": "en", "spectral_gating": "false", "deepfilternet2": "false",
                          "reference": "The cat sat."})
    v = r.json()["versions"][0]
    assert v["wer"] == pytest.approx(1 / 3) and v["alignment"][-1]["op"] == "insert"


def test_transcribe_validation(client):
    f = {"file": ("a.wav", _wav_bytes(), "audio/wav")}
    assert client.post("/api/transcribe", files=f, data={"language": "fr"}).status_code == 400
    assert client.post("/api/transcribe", files={"file": ("a.exe", b"MZ", "application/octet-stream")},
                       data={"language": "en"}).status_code == 400
    silent = client.post("/api/transcribe", files={"file": ("s.wav", _wav_bytes(silent=True), "audio/wav")},
                         data={"language": "en"})
    assert silent.status_code == 422


def test_upload_size_limit(client, monkeypatch):
    import src.api as api
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 1000)
    r = client.post("/api/transcribe", files={"file": ("a.wav", _wav_bytes(), "audio/wav")}, data={"language": "en"})
    assert r.status_code == 413


def test_audio_path_traversal_blocked(client):
    assert client.get("/api/jobs/../../etc/audio/original").status_code == 404
    assert client.get("/api/jobs/" + "a" * 32 + "/audio/passwd").status_code == 404
    assert client.get("/api/jobs/" + "a" * 32 + "/audio/original").status_code == 404


def test_info(client):
    body = client.get("/api/info").json()
    assert set(body["languages"]) == {"en", "ar"} and body["snrs_db"] == [20, 10, 0]
    assert body["asr"]["decoding"]["task"] == "transcribe"


@pytest.mark.skipif(not __import__("pathlib").Path("results/experiments/pilot/report").is_dir(),
                    reason="pilot report not generated")
def test_runs_report_examples(client):
    runs = client.get("/api/runs").json()
    assert any(r["name"] == "pilot" and r["has_report"] for r in runs)
    rep = client.get("/api/runs/pilot/report", params={"language": "ar", "part": "test"}).json()
    assert {r["condition"] for r in rep["summary"]} == {"clean", "snr20", "snr10", "snr0"}
    assert rep["language"] == "ar" and rep["comparisons"] and rep["target"]
    ex = client.get("/api/runs/pilot/examples", params={"language": "en", "part": "test", "condition": "snr0"}).json()
    from src.enhancement import METHODS
    got = set(ex["items"][0]["predictions"])
    assert len(ex["items"]) == 20 and got <= set(METHODS)
    assert {"none", "spectral_gating", "deepfilternet2", "resample_control", "clearspeech_net"} <= got
    assert client.get("/api/runs/nope/report", params={"language": "en", "part": "dev"}).status_code == 404
    assert client.get("/api/runs/pilot/report", params={"language": "xx", "part": "dev"}).status_code == 422


def test_frontend_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "ClearSpeech" in r.text
    assert client.get("/app.js").status_code == 200


def test_clearspeech_net_option(client):
    r = client.post("/api/transcribe", files={"file": ("a.wav", _wav_bytes(), "audio/wav")},
                    data={"language": "ar", "spectral_gating": "false", "deepfilternet2": "false",
                          "clearspeech_net": "true"})
    assert r.status_code == 200, r.text
    keys = [v["key"] for v in r.json()["versions"]]
    assert keys == ["original", "clearspeech_net"]
    assert client.get(r.json()["versions"][1]["audio_url"]).status_code == 200
    info = client.get("/api/info").json()
    assert "clearspeech_net" in info and "available" in info["clearspeech_net"]


def test_language_warnings():
    from src.api import language_warnings
    det_ar = {"language": "ar", "probability": 0.93}
    w = language_warnings("en", det_ar, "ذهب الطالب إلى المكتبة")
    assert {x["code"] for x in w} == {"language_mismatch", "reference_script"}
    assert language_warnings("ar", det_ar, "ذهب الطالب") == []
    assert language_warnings("ar", {"language": "en", "probability": 0.3}, "") == []  # low confidence: no warning
    assert language_warnings("ar", None, "hello world")[0]["found"] == "latin"
