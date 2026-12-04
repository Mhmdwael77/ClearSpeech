"""Resumable, retrying per-file downloads from the Hugging Face Hub.

``huggingface_hub`` keeps partial files (``*.incomplete``) in its cache and resumes them on the
next call, so a dropped connection costs only a retry, never a restart from zero. Every file is
pinned to a repository revision so the data cannot change under an experiment.
"""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")  # slow, unstable links: long read timeout
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # plain HTTP: progress lands in *.incomplete and resumes from it


def disk_free_gb(path: str | Path = ".") -> float:
    return shutil.disk_usage(Path(path).resolve().anchor or ".").free / 1e9


def hf_file_size(repo: str, filename: str, revision: str, repo_type: str = "dataset") -> int:
    from huggingface_hub import HfApi

    info = HfApi().get_paths_info(repo, [filename], revision=revision, repo_type=repo_type)
    return int(info[0].size or 0) if info else 0


def hf_download(repo: str, filename: str, revision: str, repo_type: str = "dataset",
                max_retries: int = 30, min_free_gb: float = 2.0, token: str | bool | None = None) -> Path:
    """Download one file with resume + exponential-backoff retries. Returns the cached local path."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    need = hf_file_size(repo, filename, revision, repo_type) / 1e9
    free = disk_free_gb()
    if free - need < min_free_gb:
        raise RuntimeError(f"Not enough disk for {filename}: need {need:.2f} GB, free {free:.2f} GB")
    delay = 5.0
    for attempt in range(1, max_retries + 1):
        try:
            return Path(hf_hub_download(repo, filename, repo_type=repo_type, revision=revision, token=token))
        except (GatedRepoError, RepositoryNotFoundError):
            raise  # needs a manual step (access request / login): never retried or worked around
        except Exception as exc:  # network errors: resume on the next attempt
            print(f"  [{filename}] attempt {attempt}/{max_retries} failed ({type(exc).__name__}: {str(exc)[:120]}); "
                  f"retrying in {delay:.0f}s", flush=True)
            time.sleep(delay)
            delay = min(delay * 1.5, 120)
    raise RuntimeError(f"Download of {repo}/{filename} failed after {max_retries} attempts")
