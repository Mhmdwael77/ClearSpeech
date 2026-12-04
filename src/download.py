"""Resumable, retrying per-file downloads from the Hugging Face Hub (slow / unstable links).

Why not just ``hf_hub_download``: on this link it twice froze on a dead connection without ever
timing out. This module streams the file itself with ``requests``:
  * HTTP ``Range`` resume from ``<target>.part`` - a dropped connection costs only a retry;
  * a hard per-read timeout (``read_timeout_s``) - a silent connection is closed and reopened;
  * exponential-backoff retries; a SHA-256 check when the Hub publishes one (LFS files);
  * every file pinned to a repository revision; disk space checked before downloading;
  * gated / missing repositories are NOT retried or worked around: they raise with instructions.
Files already present in the standard Hugging Face cache are reused without downloading.
"""
from __future__ import annotations

import hashlib
import io
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

CACHE = Path(os.environ.get("CLEARSPEECH_DATA_DIR", "data")) / "cache" / "hf"  # keep downloads out of synced folders if needed


class ManualStepRequired(RuntimeError):
    """A dataset needs a human action (accept terms, log in, provide a token)."""


def disk_free_gb(path: str | Path = ".") -> float:
    return shutil.disk_usage(Path(path).resolve().anchor or ".").free / 1e9


def _token(token):
    if token not in (None, True):
        return token or None
    from huggingface_hub import get_token
    return get_token()


def hf_file_info(repo: str, filename: str, revision: str, repo_type: str = "dataset", token=None) -> dict:
    from huggingface_hub import HfApi
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    try:
        info = HfApi().get_paths_info(repo, [filename], revision=revision, repo_type=repo_type, token=_token(token))
    except GatedRepoError as exc:
        raise ManualStepRequired(f"{repo} is gated: request access on https://huggingface.co/datasets/{repo} "
                                 f"and log in with `huggingface-cli login` (token with read access).") from exc
    except RepositoryNotFoundError as exc:
        raise ManualStepRequired(f"{repo} not found or not visible without login: check the name, request "
                                 f"access, then `huggingface-cli login`.") from exc
    if not info:
        raise FileNotFoundError(f"{filename} not found in {repo}@{revision}")
    lfs = getattr(info[0], "lfs", None)
    return {"size": int(info[0].size or 0), "sha256": getattr(lfs, "sha256", None) if lfs else None}


def hf_file_size(repo: str, filename: str, revision: str, repo_type: str = "dataset", token=None) -> int:
    return hf_file_info(repo, filename, revision, repo_type, token)["size"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def hf_download(repo: str, filename: str, revision: str, repo_type: str = "dataset", max_retries: int = 50,
                min_free_gb: float = 2.0, token=None, read_timeout_s: float = 60.0, log=print) -> Path:
    """Download one file (resume + retries + per-read timeout). Returns the local path."""
    import requests
    from huggingface_hub import hf_hub_url, try_to_load_from_cache

    cached = try_to_load_from_cache(repo, filename, revision=revision, repo_type=repo_type)
    if isinstance(cached, str) and Path(cached).is_file():
        return Path(cached)
    target = CACHE / repo.replace("/", "__") / revision / filename
    if target.is_file():
        return target
    info = hf_file_info(repo, filename, revision, repo_type, token)
    part = target.with_name(target.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    free = disk_free_gb()
    if free - (info["size"] - have) / 1e9 < min_free_gb:
        raise RuntimeError(f"Not enough disk for {filename}: need {(info['size'] - have) / 1e9:.2f} GB, "
                           f"free {free:.2f} GB")
    target.parent.mkdir(parents=True, exist_ok=True)
    url = hf_hub_url(repo, filename, repo_type=repo_type, revision=revision)
    tok = _token(token)
    headers = {"Authorization": f"Bearer {tok}"} if tok else {}
    delay, attempt = 5.0, 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        if info["size"] and have >= info["size"]:
            break
        attempt += 1
        try:
            h = dict(headers, Range=f"bytes={have}-") if have else headers
            with requests.get(url, headers=h, stream=True, timeout=(30, read_timeout_s)) as r:
                if r.status_code in (401, 403):
                    raise ManualStepRequired(f"HTTP {r.status_code} for {repo}/{filename}: request access on "
                                             f"https://huggingface.co/datasets/{repo}, then `huggingface-cli login`.")
                r.raise_for_status()
                if have and r.status_code != 206:  # server ignored Range: start over
                    part.unlink()
                    have = 0
                with open(part, "ab") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            delay = 5.0
        except ManualStepRequired:
            raise
        except Exception as exc:  # network trouble: keep the .part and resume
            if attempt >= max_retries:
                raise RuntimeError(f"{repo}/{filename}: failed after {attempt} attempts ({exc})") from exc
            got = part.stat().st_size if part.exists() else 0
            log(f"  [{filename}] {got / 1e6:.0f}/{info['size'] / 1e6:.0f} MB, attempt {attempt} interrupted "
                f"({type(exc).__name__}); resuming in {delay:.0f}s")
            time.sleep(delay)
            delay = min(delay * 1.5, 120)
    if info["sha256"] and _sha256(part) != info["sha256"]:
        part.unlink()
        raise RuntimeError(f"{repo}/{filename}: SHA-256 mismatch - partial file removed, run again")
    part.replace(target)
    return target


class ResumableHTTPReader(io.RawIOBase):
    """Sequential, read-only file object over HTTP that survives dropped connections.

    On a read error or a silent connection (``read_timeout_s``) it reconnects with ``Range: bytes=<pos>-``
    and continues from the exact byte already consumed, so a streaming consumer (e.g. ``tarfile`` in
    ``r|xz`` mode) never notices. Nothing is written to disk: used for huge archives of which only a
    subset is needed.
    """

    def __init__(self, url: str, token=None, read_timeout_s: float = 60.0, max_retries: int = 200, log=print):
        super().__init__()
        self.url, self.read_timeout_s, self.max_retries, self.log = url, read_timeout_s, max_retries, log
        tok = _token(token)
        self.headers = {"Authorization": f"Bearer {tok}"} if tok else {}
        self.pos, self.resp, self.it, self.buf, self.retries = 0, None, None, b"", 0
        self.total: int | None = None  # full size, learned from the first response

    def readable(self):
        return True

    def _connect(self):
        import requests

        if self.resp is not None:
            self.resp.close()
        h = dict(self.headers, Range=f"bytes={self.pos}-") if self.pos else dict(self.headers)
        self.resp = requests.get(self.url, headers=h, stream=True, timeout=(30, self.read_timeout_s))
        if self.resp.status_code in (401, 403):
            raise ManualStepRequired(f"HTTP {self.resp.status_code} for {self.url}: access or login needed")
        self.resp.raise_for_status()
        if self.pos and self.resp.status_code != 206:
            raise RuntimeError("server ignored the Range header; cannot resume the stream")
        if self.total is None:
            cr = self.resp.headers.get("Content-Range", "")
            if "/" in cr and cr.rsplit("/", 1)[1].isdigit():
                self.total = int(cr.rsplit("/", 1)[1])
            elif self.resp.headers.get("Content-Length", "").isdigit():
                self.total = self.pos + int(self.resp.headers["Content-Length"])
        self.it = self.resp.iter_content(1 << 20)

    def readinto(self, b) -> int:
        while not self.buf:
            try:
                if self.it is None:
                    self._connect()
                self.buf = next(self.it)
            except StopIteration:
                if self.total is None or self.pos >= self.total:
                    return 0  # genuine end of file
                # the connection ended early without an error: reconnect from the current byte
                self.retries += 1
                if self.retries > self.max_retries:
                    raise RuntimeError(f"stream ended early {self.retries} times at byte {self.pos}")
                self.log(f"  stream ended early at {self.pos / 1e6:.0f}/{self.total / 1e6:.0f} MB; reconnecting")
                self.it = None
            except ManualStepRequired:
                raise
            except Exception as exc:
                self.retries += 1
                if self.retries > self.max_retries:
                    raise RuntimeError(f"stream failed after {self.retries} reconnects at byte {self.pos}") from exc
                self.log(f"  stream interrupted at {self.pos / 1e6:.0f} MB ({type(exc).__name__}); reconnecting")
                time.sleep(min(5 * self.retries, 60))
                self.it = None
        n = min(len(b), len(self.buf))
        b[:n] = self.buf[:n]
        self.buf = self.buf[n:]
        self.pos += n
        return n

    def close(self):
        if self.resp is not None:
            self.resp.close()
        super().close()
