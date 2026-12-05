"""Data root: keep large data outside synced folders (e.g. OneDrive).

Config values and manifest columns store data paths as ``data/...`` (relative to the project).
When ``CLEARSPEECH_DATA_DIR`` is set, those paths are read from that directory instead
(``data/eval_v2/x.flac`` -> ``$CLEARSPEECH_DATA_DIR/eval_v2/x.flac``). Absolute paths and paths
outside ``data/`` are returned unchanged, so existing manifests stay valid as written.
"""
from __future__ import annotations

import os
from pathlib import Path

DATA_ENV = "CLEARSPEECH_DATA_DIR"


def data_root() -> Path:
    return Path(os.environ.get(DATA_ENV) or "data")


def resolve_data_path(p):
    """Map a ``data/...`` path onto the configured data root; same type (str/Path) as the input."""
    if p is None or p == "":
        return p
    root = os.environ.get(DATA_ENV)
    s = str(p).replace("\\", "/")
    if not root or Path(s).is_absolute() or not (s == "data" or s.startswith("data/")):
        return p
    out = Path(root) / s[5:] if s != "data" else Path(root)
    return out.as_posix() if isinstance(p, str) else out


def resolve_tree(node):
    """Apply resolve_data_path to every string in a nested config structure."""
    if isinstance(node, dict):
        return {k: resolve_tree(v) for k, v in node.items()}
    if isinstance(node, list):
        return [resolve_tree(v) for v in node]
    return resolve_data_path(node) if isinstance(node, str) else node
