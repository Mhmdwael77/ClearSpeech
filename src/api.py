"""ClearSpeech web API + static frontend (FastAPI).

Serves ``frontend/`` and exposes the existing pipeline over HTTP:

    GET  /api/info                         configuration, datasets, device, tuned settings
    POST /api/transcribe                   upload audio -> original / spectral gating / DeepFilterNet2 transcripts
    GET  /api/jobs/{job}/audio/{version}   processed audio of a transcription job
    GET  /api/runs                         experiment runs with reports
    GET  /api/runs/{run}/report            per-language summary, comparisons, target check, noise breakdown
    GET  /api/runs/{run}/examples          reference vs. predictions of every method for one condition

Run locally:  python -m src.api          (http://127.0.0.1:8000)
Accuracy metrics are only returned when the user supplies a reference transcript.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Callable

import jiwer
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .app import analyze, read_upload
from .audio_io import AudioLoadError
from .config import load_config
from .evaluation import score_utterance
from .text_normalization import get_normalizer

ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT / "frontend"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_JOBS_KEPT = 30
VERSION_KEYS = {"Original": "original", "Spectral gating": "spectral_gating", "DeepFilterNet2": "deepfilternet2",
                "ClearSpeechNet (ours)": "clearspeech_net", "ClearSpeechNet-ASR (ours, v2)": "clearspeech_net_asr",
                "ClearSpeechNet v3 (ours)": "clearspeech_net_v3", "ClearSpeechNet v4 (ours)": "clearspeech_net_v4"}
_JOB_RE = re.compile(r"^[0-9a-f]{32}$")
_ALLOWED_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".webm", ".m4a", ".mp4", ".opus", ".aac"}


def _clean(obj):
    """JSON-safe: NaN/inf -> None, numpy scalars -> Python."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        obj = obj.item()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def word_alignment(reference: str, hypothesis: str) -> list[dict]:
    """Word-level alignment of normalized texts: equal / substitute / delete / insert spans."""
    ref_w, hyp_w = reference.split(), hypothesis.split()
    if not ref_w and not hyp_w:
        return []
    if not ref_w:
        return [{"op": "insert", "ref": [], "hyp": hyp_w}]
    if not hyp_w:
        return [{"op": "delete", "ref": ref_w, "hyp": []}]
    out = jiwer.process_words(reference, hypothesis)
    return [{"op": c.type, "ref": ref_w[c.ref_start_idx:c.ref_end_idx], "hyp": hyp_w[c.hyp_start_idx:c.hyp_end_idx]}
            for c in out.alignments[0]]


def _arabic_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum("؀" <= c <= "ۿ" for c in letters) / len(letters) if letters else 0.0


def language_warnings(selected: str, detected: dict | None, reference: str) -> list[dict]:
    """Advisory checks: selected language vs. Whisper's language ID and vs. the reference's script."""
    out = []
    if detected and detected["language"] != selected and detected["probability"] >= 0.5:
        out.append({"code": "language_mismatch", "detected": detected["language"],
                    "probability": detected["probability"]})
    if reference.strip():
        ratio = _arabic_ratio(reference)
        if selected == "en" and ratio > 0.5:
            out.append({"code": "reference_script", "expected": "en", "found": "ar"})
        elif selected == "ar" and ratio < 0.2:
            out.append({"code": "reference_script", "expected": "ar", "found": "latin"})
    return out


def create_app(cfg: dict | None = None, transcriber=None, enhancer_factory: Callable | None = None,
               jobs_dir: str | Path | None = None) -> FastAPI:
    cfg = cfg or load_config(ROOT / "configs" / "clearspeech.yaml")
    results_dir = (ROOT / cfg["paths"]["results"] / "experiments").resolve()
    jobs_dir = Path(jobs_dir or Path(tempfile.gettempdir()) / "clearspeech_jobs")
    jobs_dir.mkdir(parents=True, exist_ok=True)
    gpu_lock = threading.Lock()
    state = {"transcriber": transcriber}

    app = FastAPI(title="ClearSpeech", docs_url="/api/docs", openapi_url="/api/openapi.json")

    # ------------------------------------------------------------------ helpers
    def get_transcriber():
        if state["transcriber"] is None:
            from .asr_router import build_app_transcriber  # EN -> Whisper Small, AR -> ECHO C-T
            state["transcriber"] = build_app_transcriber(cfg)
        return state["transcriber"]

    def run_dir(run: str) -> Path:
        names = {p.name for p in results_dir.iterdir() if p.is_dir()} if results_dir.is_dir() else set()
        if run not in names:
            raise HTTPException(404, f"Unknown run '{run}'")
        return results_dir / run

    def cs_checkpoint(method: str = "clearspeech_net") -> Path:
        return ROOT / cfg["enhancement"][method]["checkpoint"]

    def prune_jobs():
        jobs = sorted((p for p in jobs_dir.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
        for old in jobs[:-MAX_JOBS_KEPT]:
            shutil.rmtree(old, ignore_errors=True)

    def read_csv(path: Path) -> list[dict]:
        if not path.is_file():
            return []
        return _clean(pd.read_csv(path, keep_default_na=False, na_values=[""]).to_dict("records"))

    def clearspeech_net_info(method: str = "clearspeech_net") -> dict:
        cs = cfg["enhancement"][method]
        out = {"available": cs_checkpoint(method).is_file(), "checkpoint": cs["checkpoint"]}
        summ = cs_checkpoint(method).parent / "training_summary.json"
        if summ.is_file():
            s = json.loads(summ.read_text(encoding="utf-8"))
            out.update(parameters=s.get("parameters"), epochs=s.get("epochs_run"), best_epoch=s.get("best_epoch"),
                       val_si_sdr_improvement_db=s.get("final", {}).get("val_si_sdr_improvement_db"))
        # each model names the separation audit of the data it was trained on (pilot vs. v2 50 h set)
        audit = ROOT / cs.get("training_audit", Path(cfg["paths"]["manifests"]) / "train_audit.json")
        if audit.is_file():
            a = json.loads(audit.read_text(encoding="utf-8"))
            hours = a.get("train_hours")
            if hours is None and isinstance(a.get("hours"), dict):   # v2 audit: hours per language/split
                hours = round(sum(v for k, v in a["hours"].items() if k.endswith("_train")), 2)
            out.update(train_hours=hours, train_audit_passed=a.get("passed"))
        tuned = ROOT / cs["tuned_params_file"]
        if tuned.is_file():
            out["mask_floor"] = {k: v["best_params"]["mask_floor"]
                                 for k, v in json.loads(tuned.read_text(encoding="utf-8"))["languages"].items()}
        return out

    def app_asr_info() -> dict:
        """Which recognizer serves each language in the app (results tables: Whisper Small for both)."""
        from .echo_ct import adapter_available

        e = cfg.get("echo_ct", {})
        adapter = Path(e.get("adapter_dir", "models/echo_ct/adapter"))
        adapter = adapter if adapter.is_absolute() else ROOT / adapter
        routing = cfg.get("app_asr", {"en": "whisper_small", "ar": "whisper_small"})
        return {"en": routing.get("en", "whisper_small"), "ar": routing.get("ar", "whisper_small"),
                "echo_ct": {"base_model": e.get("base_model"), "revision": e.get("revision"),
                            "adapter_available": adapter_available(adapter), "lora_rank": 16,
                            "window_s": e.get("window_s", 30)},
                "results_measured_with": "whisper_small"}

    # ------------------------------------------------------------------ info
    @app.get("/api/info")
    def info():
        import torch

        tuned_path = ROOT / cfg["enhancement"]["spectral_gating"]["tuned_params_file"]
        tuned = json.loads(tuned_path.read_text(encoding="utf-8")) if tuned_path.is_file() else {}
        audits = {}
        for lang in cfg["languages"]:
            p = ROOT / cfg["paths"]["manifests"] / f"speech_{lang}_audit.json"
            if p.is_file():
                audits[lang] = json.loads(p.read_text(encoding="utf-8"))
        noise_audit = ROOT / cfg["paths"]["manifests"] / "noise_audit.json"
        return _clean({
            "languages": {k: {"dataset": v["dataset"], "whisper_language": v["whisper_language"],
                              "dev_split": v["dev_split"], "test_split": v["test_split"],
                              "utterances_per_part": v["pilot_utterances_per_part"]}
                          for k, v in cfg["languages"].items()},
            "snrs_db": cfg["mixing"]["snrs_db"], "peak_limit": cfg["mixing"]["peak_limit"],
            "methods": cfg["enhancement"]["methods"], "asr": cfg["asr"], "seed": cfg["seed"],
            "app_asr": app_asr_info(),
            "noise": {"source": cfg["noise"]["source"], "categories": cfg["noise"]["categories"],
                      "files_per_category_per_part": cfg["noise"]["files_per_category_per_part"],
                      "audit": json.loads(noise_audit.read_text(encoding="utf-8")) if noise_audit.is_file() else None},
            "spectral_gating": {lang: {"params": e.get("best_params"), "dev_wer": e.get("best_dev_wer")}
                                for lang, e in tuned.get("languages", {}).items()},
            "deepfilternet2": cfg["enhancement"]["deepfilternet2"],
            "resample_control": cfg["enhancement"]["resample_control"],
            "clearspeech_net": clearspeech_net_info(),
            "clearspeech_net_asr": clearspeech_net_info("clearspeech_net_asr"),
            "clearspeech_net_v3": clearspeech_net_info("clearspeech_net_v3"),
            "clearspeech_net_v4": clearspeech_net_info("clearspeech_net_v4"),
            "normalization": cfg["evaluation"]["normalization"],
            "bootstrap_samples": cfg["evaluation"]["bootstrap_samples"],
            "dataset_audits": audits,
            "device": {"cuda": torch.cuda.is_available(),
                       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
            "model_loaded": state["transcriber"] is not None,
        })

    # ------------------------------------------------------------------ transcription
    @app.post("/api/transcribe")
    def transcribe(file: UploadFile = File(...), language: str = Form("en"), spectral_gating: bool = Form(True),
                   deepfilternet2: bool = Form(True), reference: str = Form(""),
                   clearspeech_net: bool = Form(False), clearspeech_net_asr: bool = Form(False),
                   clearspeech_net_v3: bool = Form(False), clearspeech_net_v4: bool = Form(False)):
        if language not in cfg["languages"]:
            raise HTTPException(400, "language must be 'en' or 'ar'")
        for flag, meth in ((clearspeech_net, "clearspeech_net"), (clearspeech_net_asr, "clearspeech_net_asr"),
                           (clearspeech_net_v3, "clearspeech_net_v3"), (clearspeech_net_v4, "clearspeech_net_v4")):
            if flag and enhancer_factory is None and not cs_checkpoint(meth).is_file():
                raise HTTPException(409, f"{meth} is not trained yet (run scripts/train_enhancer.py)")
        suffix = Path(file.filename or "upload.wav").suffix.lower() or ".wav"
        if suffix not in _ALLOWED_SUFFIXES:
            raise HTTPException(400, f"Unsupported file type '{suffix}'")
        prune_jobs()
        job = uuid.uuid4().hex
        job_dir = jobs_dir / job
        job_dir.mkdir()
        upload = job_dir / f"original{suffix}"
        size = 0
        with open(upload, "wb") as fh:
            while chunk := file.file.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    fh.close()
                    shutil.rmtree(job_dir, ignore_errors=True)
                    raise HTTPException(413, "File too large (max 50 MB)")
                fh.write(chunk)
        try:
            with gpu_lock:
                res = analyze(str(upload), language, spectral_gating, deepfilternet2, reference,
                              transcriber=get_transcriber(), enhancer_factory=enhancer_factory,
                              out_dir=str(job_dir), use_cs=clearspeech_net, use_cs_asr=clearspeech_net_asr,
                              use_v3=clearspeech_net_v3, use_v4=clearspeech_net_v4)
                detected = None
                asr = get_transcriber()
                if hasattr(asr, "detect_language"):
                    try:
                        audio_in = read_upload(str(upload))
                        try:  # the router detects with the backend serving this language
                            detected = asr.detect_language(audio_in, language=language)
                        except TypeError:  # a plain WhisperTranscriber takes no language
                            detected = asr.detect_language(audio_in)
                    except Exception:  # detection is advisory only
                        detected = None
        except (ValueError, AudioLoadError) as exc:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(422, str(exc))

        normalize = get_normalizer(language, cfg["evaluation"]["normalization"].get(language, {}))
        ref_n = normalize(reference) if reference.strip() else ""
        versions = []
        for row in res["rows"]:
            key = VERSION_KEYS[row["Version"]]
            v = {"key": key, "transcript": row["Transcript"], "enhancement_time_s": row["Enhancement time (s)"],
                 "asr_time_s": row["ASR time (s)"], "audio_url": f"/api/jobs/{job}/audio/{key}"}
            if res["has_reference"] and "WER" in row:
                hyp_n = normalize(row["Transcript"])
                s = score_utterance(ref_n, hyp_n)  # unrounded, same normalized texts as the alignment
                v.update(wer=s.wer, cer=s.cer, alignment=word_alignment(ref_n, hyp_n))
            versions.append(v)
        warnings = language_warnings(language, detected, reference) + res.get("warnings", [])
        return _clean({"job": job, "language": language, "duration_s": res["duration_s"],
                       "has_reference": res["has_reference"], "reference_normalized": ref_n, "versions": versions,
                       "detected_language": detected, "warnings": warnings})

    @app.get("/api/jobs/{job}/audio/{version}")
    def job_audio(job: str, version: str):
        if not _JOB_RE.match(job) or version not in VERSION_KEYS.values():
            raise HTTPException(404, "Not found")
        job_dir = jobs_dir / job
        if version == "original":
            matches = sorted(job_dir.glob("original.*"))
            path = matches[0] if matches else None
        else:
            path = job_dir / f"{version}.wav"
        if path is None or not path.is_file():
            raise HTTPException(404, "Not found")
        return FileResponse(path)

    # ------------------------------------------------------------------ results
    @app.get("/api/runs")
    def runs():
        out = []
        if results_dir.is_dir():
            for d in sorted(p for p in results_dir.iterdir() if p.is_dir()):
                parts = sorted({tuple(f.stem.split("_")[2:4]) for f in d.glob("per_utterance_*_*.csv")})
                env = d / "environment.json"
                out.append({"name": d.name, "has_report": (d / "report").is_dir(),
                            "language_parts": [{"language": l, "part": p} for l, p in parts],
                            "timestamp": json.loads(env.read_text(encoding="utf-8")).get("timestamp")
                            if env.is_file() else None})
        return out

    @app.get("/api/runs/{run}/report")
    def report(run: str, language: str = Query(..., pattern="^(en|ar)$"),
               part: str = Query(..., pattern="^(dev|test)$")):
        rep = run_dir(run) / "report"
        tag = f"{language}_{part}"
        summary = read_csv(rep / f"{tag}_summary.csv")
        if not summary:
            raise HTTPException(404, f"No report for {language}/{part}. Run: python -m src.report --run-name {run}")
        per_utt = run_dir(run) / f"per_utterance_{tag}.csv"
        meta = {}
        if per_utt.is_file():
            df = pd.read_csv(per_utt, usecols=["dataset", "utterance_id", "audio_duration_s", "method", "condition"])
            base = df[(df.method == "none") & (df.condition == "clean")]
            meta = {"dataset": df.dataset.iloc[0], "n_utterances": int(df.utterance_id.nunique()),
                    "audio_minutes": float(base.audio_duration_s.sum() / 60)}
        return _clean({"run": run, "language": language, "part": part, **meta, "summary": summary,
                       "comparisons": read_csv(rep / f"{tag}_vs_unenhanced.csv"),
                       "target": read_csv(rep / f"{tag}_target_check.csv"),
                       "by_noise": read_csv(rep / f"{tag}_by_noise_category.csv")})

    @app.get("/api/runs/{run}/examples")
    def examples(run: str, language: str = Query(..., pattern="^(en|ar)$"),
                 part: str = Query(..., pattern="^(dev|test)$"),
                 condition: str = Query("snr0", pattern="^(clean|snr\\d+)$")):
        path = run_dir(run) / f"per_utterance_{language}_{part}.csv"
        if not path.is_file():
            raise HTTPException(404, "No per-utterance results")
        df = pd.read_csv(path, keep_default_na=False, na_values=[""])
        df = df[(df.condition == condition) & (df.status == "ok")]
        items = []
        for utt, g in df.groupby("utterance_id", sort=True):
            first = g.iloc[0]
            preds = {r.method: {"text": r.predicted_text, "wer": r.wer, "cer": r.cer,
                                "errors": int(r.substitutions + r.deletions + r.insertions)}
                     for r in g.itertuples()}
            items.append({"utterance_id": utt, "speaker_id": first.speaker_id, "noise_category": first.noise_category,
                          "noise_id": first.noise_id, "reference": first.reference_text,
                          "reference_words": int(first.reference_word_count), "predictions": preds})
        return _clean({"condition": condition, "items": items})

    # ------------------------------------------------------------------ frontend
    if FRONTEND_DIR.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

    @app.exception_handler(Exception)
    def _unhandled(_request, exc):  # never leak stack traces to the browser
        return JSONResponse(status_code=500, content={"detail": f"Internal error: {type(exc).__name__}"})

    return app


def main() -> None:
    import logging

    import uvicorn

    logging.basicConfig(level=logging.INFO)
    host = os.environ.get("CLEARSPEECH_HOST", "127.0.0.1")
    port = int(os.environ.get("CLEARSPEECH_PORT", "8000"))
    print(f"ClearSpeech running at http://{host}:{port}")
    uvicorn.run(create_app(), host=host, port=port)


if __name__ == "__main__":
    main()
