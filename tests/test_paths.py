"""Data root redirection (CLEARSPEECH_DATA_DIR) for data kept outside synced folders."""
from pathlib import Path

from src.paths import resolve_data_path, resolve_tree


def test_resolve_data_path(monkeypatch):
    monkeypatch.delenv("CLEARSPEECH_DATA_DIR", raising=False)
    assert resolve_data_path("data/eval_v2/a.flac") == "data/eval_v2/a.flac"
    monkeypatch.setenv("CLEARSPEECH_DATA_DIR", "D:/store")
    assert resolve_data_path("data/eval_v2/a.flac") == "D:/store/eval_v2/a.flac"
    assert resolve_data_path(r"data\mixtures\x.wav") == "D:/store/mixtures/x.wav"
    assert resolve_data_path(Path("data/x.csv")) == Path("D:/store/x.csv")
    assert resolve_data_path("configs/tuned/v2/a.json") == "configs/tuned/v2/a.json"   # not data
    assert resolve_data_path("database/a") == "database/a"                              # prefix only
    assert resolve_data_path("C:/abs/data/a") == "C:/abs/data/a"                        # absolute
    cfg = resolve_tree({"paths": {"m": "data/manifests/v2", "r": "results"}, "g": [0.2, "data/x"], "n": None})
    assert cfg == {"paths": {"m": "D:/store/manifests/v2", "r": "results"}, "g": [0.2, "D:/store/x"], "n": None}
