"""Configuration loading with dotted-key overrides."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path("configs/clearspeech.yaml")
LANGUAGES = ("en", "ar")
PARTS = ("dev", "test")


def load_config(path: str | Path = DEFAULT_CONFIG, overrides: list[str] | None = None) -> dict:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    for item in overrides or []:
        key, _, raw = item.partition("=")
        set_dotted(cfg, key.strip(), yaml.safe_load(raw))
    from src.paths import resolve_tree
    return resolve_tree(cfg)  # data/... -> $CLEARSPEECH_DATA_DIR/... when set


def set_dotted(cfg: dict, key: str, value: Any) -> None:
    node = cfg
    *parents, last = key.split(".")
    for p in parents:
        node = node.setdefault(p, {})
    node[last] = value


def lang_cfg(cfg: dict, language: str) -> dict:
    if language not in cfg["languages"]:
        raise ValueError(f"Unknown language '{language}'. Configured: {list(cfg['languages'])}")
    return cfg["languages"][language]


def split_for_part(cfg: dict, language: str, part: str) -> str:
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}")
    return lang_cfg(cfg, language)[f"{part}_split"]


def manifest_path(cfg: dict, language: str, part: str) -> Path:
    return Path(cfg["paths"]["manifests"]) / f"speech_{language}_{part}.csv"


def noise_manifest_path(cfg: dict) -> Path:
    return Path(cfg["paths"]["manifests"]) / "noise.csv"


def mixture_manifest_path(cfg: dict, language: str, part: str) -> Path:
    return Path(cfg["paths"]["mixtures"]) / f"mixtures_{language}_{part}.csv"


def snapshot(cfg: dict) -> dict:
    return copy.deepcopy(cfg)
