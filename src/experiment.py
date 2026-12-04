"""Experiment runner: mixture x enhancement method -> Whisper Small -> per-utterance scores.

Pipelines per language (identical Whisper checkpoint + decoding for all):
    clean -> Whisper                         (condition=clean, method=none)
    noisy -> Whisper                         (condition=snrXX, method=none)
    noisy -> Spectral Gating -> Whisper      (method=spectral_gating)
    noisy -> DeepFilterNet2 -> Whisper       (method=deepfilternet2)
    noisy -> 16k->48k->16k -> Whisper        (method=resample_control)
With ``enhancement.enhance_clean`` the enhancers are also applied to clean speech.

Usage:
    python -m src.experiment --languages en ar --parts dev --run-name pilot
    python -m src.experiment --languages en --parts test --methods none deepfilternet2 --run-name pilot
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
import yaml
from tqdm import tqdm

from .audio_io import AudioLoadError, load_audio, save_audio
from .config import lang_cfg, load_config, mixture_manifest_path
from .enhancement import METHODS, build_enhancer, timed_enhance
from .evaluation import score_utterance
from .mixing import read_mixture_manifest
from .text_normalization import get_normalizer
from .whisper_baseline import DecodingConfig, WhisperTranscriber

logger = logging.getLogger("clearspeech.experiment")
SR = 16_000


# ----------------------------------------------------------------------------- helpers
def build_transcriber(cfg: dict) -> WhisperTranscriber:
    a = cfg["asr"]
    dec = dict(a["decoding"])
    dec.setdefault("language", "en")
    return WhisperTranscriber(model_name=a["model_name"], device=a["device"], decoding=DecodingConfig(**dec),
                              download_root=a.get("download_root"), warmup=True)


def load_spectral_gating_params(cfg: dict, language: str, part: str) -> tuple[dict, str]:
    """Tuned (dev-only) params if available, else config defaults. Returns (params, provenance)."""
    sg = cfg["enhancement"]["spectral_gating"]
    path = Path(sg.get("tuned_params_file") or "")
    if path.is_file():
        tuned = json.loads(path.read_text(encoding="utf-8"))
        if language in tuned.get("languages", {}):
            entry = tuned["languages"][language]
            if entry.get("tuned_on_part") != "dev":
                raise RuntimeError("Spectral gating parameters must be tuned on dev data only")
            return {**sg["defaults"], **entry["best_params"]}, f"tuned on dev ({path})"
    if part == "test":
        logger.warning("No dev-tuned spectral gating params for '%s'; using config defaults on TEST.", language)
    return dict(sg["defaults"]), "config defaults (untuned)"


def load_clearspeech_net_params(cfg: dict, language: str, part: str,
                                method: str = "clearspeech_net") -> tuple[dict, str]:
    """Dev-tuned mask floor for one of our models if available, else the configured / default floor."""
    cs = cfg["enhancement"][method]
    if cs.get("mask_floor") is not None:
        return {"mask_floor": cs["mask_floor"]}, "config (fixed)"
    path = Path(cs.get("tuned_params_file") or "")
    if path.is_file():
        entry = json.loads(path.read_text(encoding="utf-8")).get("languages", {}).get(language)
        if entry:
            if entry.get("tuned_on_part") != "dev":
                raise RuntimeError("ClearSpeechNet mask floor must be tuned on dev data only")
            return dict(entry["best_params"]), f"tuned on dev ({path})"
    if part == "test":
        logger.warning("No dev-tuned ClearSpeechNet mask floor for '%s'; using 0.1 on TEST.", language)
    return {"mask_floor": 0.1}, "default (untuned)"


def _key(row: dict) -> tuple:
    return (row["method_label"], row["mixture_id"])


# ----------------------------------------------------------------------------- core
def run_language_part(cfg: dict, language: str, part: str, methods: list[str], transcriber: WhisperTranscriber,
                      enhancers: dict | None = None, conditions: list[str] | None = None,
                      sg_params: dict | None = None, method_label: str | None = None,
                      cs_params: dict | None = None,
                      audio_out: Path | None = None, done: set | None = None,
                      show_progress: bool = True, max_utterances: int | None = None) -> list[dict]:
    """Process one language/part. Returns per-utterance rows (one per mixture x method)."""
    lc = lang_cfg(cfg, language)
    whisper_lang = lc["whisper_language"]
    norm_opts = cfg["evaluation"]["normalization"].get(language, {})
    normalize = get_normalizer(language, norm_opts)
    mixtures = read_mixture_manifest(mixture_manifest_path(cfg, language, part))
    if conditions:
        mixtures = [m for m in mixtures if m["condition"] in conditions]
    if max_utterances is not None:  # quick pilots/tests: first N utterances (manifest order)
        keep = list(dict.fromkeys(m["utterance_id"] for m in mixtures))[:max_utterances]
        mixtures = [m for m in mixtures if m["utterance_id"] in set(keep)]
    enhancers = enhancers if enhancers is not None else {}
    enhance_clean = cfg["enhancement"].get("enhance_clean", True)
    ckpt = transcriber.checkpoint_info()
    done = done or set()
    rows: list[dict] = []

    for method in methods:
        if method not in METHODS:
            raise ValueError(f"Unknown method {method}")
        params, provenance = ({}, "")
        if method == "spectral_gating":
            params, provenance = (sg_params, "explicit") if sg_params else load_spectral_gating_params(cfg, language, part)
        ours = method in ("clearspeech_net", "clearspeech_net_asr")
        if ours:
            params, provenance = ((cs_params, "explicit") if cs_params
                                  else load_clearspeech_net_params(cfg, language, part, method))
        if method not in enhancers or method == "spectral_gating" or ours:
            if ours and method in enhancers:
                enhancers[method].mask_floor = float(params["mask_floor"])  # reuse loaded model
            else:
                enhancers[method] = build_enhancer(method, cfg["enhancement"],
                                                   spectral_gating_params=params if method == "spectral_gating" else None,
                                                   method_params=params if ours else None)
        enh = enhancers[method]
        label = method_label or method
        todo = [m for m in mixtures
                if (method == "none" or m["condition"] != "clean" or enhance_clean)
                and (label, m["mixture_id"]) not in done]
        for m in tqdm(todo, desc=f"{language}/{part}/{label}", disable=not show_progress):
            row = {
                "language": language, "dataset": m["dataset"], "split": m["split"], "part": part,
                "utterance_id": m["utterance_id"], "speaker_id": m["speaker_id"],
                "mixture_id": m["mixture_id"], "condition": m["condition"], "snr_db": m["snr_db"],
                "noise_category": m["noise_category"], "noise_id": m["noise_id"],
                "method": method, "method_label": label,
                "enhancement_params": json.dumps(enh.describe(), sort_keys=True),
                "enhancement_params_provenance": provenance,
                "reference_text": m["reference_text"],
                "clean_path": m["clean_path"], "mixture_path": m["mixture_path"],
                "whisper_language": whisper_lang, **ckpt,
            }
            try:
                audio = load_audio(m["mixture_path"], SR)
                if method == "none":
                    processed, enh_time, processed_path = audio, 0.0, m["mixture_path"]
                else:
                    processed, enh_time = timed_enhance(enh, audio, SR)
                    processed_path = ""
                    if audio_out is not None:
                        processed_path = save_audio(audio_out / label / f"{language}_{part}" /
                                                    f"{m['mixture_id']}.wav", processed).as_posix()
            except (AudioLoadError, ValueError, RuntimeError) as exc:
                rows.append({**row, "status": "error", "error": f"{type(exc).__name__}: {exc}"})
                logger.error("%s / %s: %s", label, m["mixture_id"], exc)
                continue
            res = transcriber.transcribe_array(processed, audio_path=processed_path, language=whisper_lang)
            row.update(processed_path=processed_path, enhancement_time_s=enh_time,
                       audio_duration_s=len(audio) / SR)
            if not res.ok:
                rows.append({**row, "status": "error", "error": res.error})
                continue
            ref_n, hyp_n = normalize(m["reference_text"]), normalize(res.text)
            s = score_utterance(ref_n, hyp_n)
            total_t = enh_time + res.inference_time_s
            row.update(
                predicted_text=res.text, reference_normalized=ref_n, predicted_normalized=hyp_n,
                wer=s.wer, cer=s.cer, substitutions=s.words.substitutions, deletions=s.words.deletions,
                insertions=s.words.insertions, hits=s.words.hits, reference_word_count=s.words.ref_length,
                char_errors=s.chars.errors, reference_char_count=s.chars.ref_length,
                asr_time_s=res.inference_time_s, processing_time_s=total_t,
                rtf=total_t / row["audio_duration_s"], status="ok", error="",
            )
            rows.append(row)
    return rows


def environment_info(transcriber: WhisperTranscriber) -> dict:
    import librosa
    import noisereduce
    import whisper

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "whisper": whisper.__version__, "librosa": librosa.__version__,
        "noisereduce": getattr(noisereduce, "__version__", "3.0.3"),
        "asr": transcriber.describe(),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/clearspeech.yaml")
    p.add_argument("--languages", nargs="+", default=["en", "ar"])
    p.add_argument("--parts", nargs="+", default=["dev"])
    p.add_argument("--methods", nargs="+", default=None)
    p.add_argument("--run-name", default=None)
    p.add_argument("--no-save-audio", action="store_true")
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(a.config, a.set)
    methods = a.methods or cfg["enhancement"]["methods"]
    run_name = a.run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = Path(cfg["paths"]["results"]) / "experiments" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    transcriber = build_transcriber(cfg)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
    (run_dir / "environment.json").write_text(json.dumps(environment_info(transcriber), indent=2), encoding="utf-8")

    enhancers: dict = {}
    for language in a.languages:
        for part in a.parts:
            out_csv = run_dir / f"per_utterance_{language}_{part}.csv"
            previous = pd.read_csv(out_csv, keep_default_na=False).to_dict("records") if out_csv.is_file() else []
            done = {_key(r) for r in previous if r.get("status") == "ok"}
            previous = [r for r in previous if r.get("status") == "ok"]
            rows: list[dict] = []
            for method in methods:  # save after every method: long runs lose at most one method on a crash
                rows += run_language_part(cfg, language, part, [method], transcriber, enhancers=enhancers,
                                          audio_out=None if a.no_save_audio else Path(cfg["paths"]["enhanced"]) / run_name,
                                          done=done)
                pd.DataFrame(previous + rows).to_csv(out_csv, index=False, encoding="utf-8")
            n_err = sum(r.get("status") != "ok" for r in rows)
            print(f"[{language}/{part}] {len(rows)} new rows ({n_err} errors) -> {out_csv}")
    print(f"Run directory: {run_dir}\nNext: python -m src.report --run-name {run_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
