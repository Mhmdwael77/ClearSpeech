"""ClearSpeech bilingual Gradio demo (English / Arabic).

Upload a recording, choose the language, and compare transcripts of the original audio and its
enhanced versions (spectral gating, DeepFilterNet2, ClearSpeechNet). English is transcribed by a
frozen Whisper Small, Arabic by ClearSpeech ASR (our Egyptian Arabic model). WER/CER are shown only when
the user supplies a reference transcript - never for arbitrary uploads.

Run:  python -m src.app            (then open the printed local URL)
"""
from __future__ import annotations

import logging
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .asr_guard import guarded_transcribe
from .audio_io import AudioLoadError, load_audio, save_audio
from .config import load_config
from .enhancement import build_enhancer, timed_enhance
from .evaluation import score_utterance
from .experiment import load_clearspeech_net_params, load_spectral_gating_params
from .text_normalization import get_normalizer

logger = logging.getLogger("clearspeech.app")
SR = 16_000
LANGUAGE_CHOICES = {"English": "en", "العربية (Arabic)": "ar"}
MAX_SECONDS = 300


@lru_cache(maxsize=1)
def _cfg() -> dict:
    return load_config()


@lru_cache(maxsize=1)
def _transcriber():
    """English -> Whisper Small, Arabic -> ClearSpeech ASR (built lazily, one on the GPU at a time)."""
    from .asr_router import build_app_transcriber

    return build_app_transcriber(_cfg())


@lru_cache(maxsize=4)
def _enhancer(method: str, language: str):
    cfg = _cfg()
    if method == "spectral_gating":
        return build_enhancer(method, cfg["enhancement"],
                              spectral_gating_params=load_spectral_gating_params(cfg, language, "dev")[0])
    if method.startswith("clearspeech_net"):
        return build_enhancer(method, cfg["enhancement"],
                              method_params=load_clearspeech_net_params(cfg, language, "dev", method)[0])
    return build_enhancer(method, cfg["enhancement"])


def read_upload(path: str) -> np.ndarray:
    """Load an uploaded file; falls back to FFmpeg (via Whisper) for formats libsndfile can't read."""
    try:
        audio = load_audio(path, SR)
    except AudioLoadError:
        import whisper

        try:
            audio = whisper.load_audio(path, SR)
        except Exception as exc:  # FFmpeg missing or undecodable file
            raise AudioLoadError(f"Could not decode the uploaded file: {exc}") from exc
    if audio.size == 0 or not np.any(audio):
        raise AudioLoadError("The uploaded recording is empty or silent.")
    if len(audio) / SR > MAX_SECONDS:
        raise AudioLoadError(f"Recording is longer than {MAX_SECONDS} s; please upload a shorter clip.")
    return audio


OURS_LABEL = "ClearSpeechNet (ours)"
ASR_NAMES = {"whisper_small": "Whisper Small", "clearspeech_asr": "ClearSpeech ASR"}


def app_clearspeech_net() -> str:
    """The single ClearSpeechNet shown in the app/demo (config key; v4 = best on English dev)."""
    return _cfg().get("app_clearspeech_net", "clearspeech_net_v4")


def asr_name(language: str, role: str = "baseline") -> str:
    """Recognizer for this language and role: baselines -> Whisper Small; ours -> Whisper Small (EN) / ClearSpeech ASR (AR)."""
    from .asr_router import app_routes

    key = app_routes(_cfg())[role].get(language, "whisper_small")
    return ASR_NAMES.get(key, key)


def analyze(audio_path: str | None, language: str, use_sg: bool = True, use_df: bool = True,
            reference: str = "", transcriber=None, enhancer_factory=None, out_dir: str | None = None,
            use_cs: bool = False, cs_method: str | None = None) -> dict:
    """Core demo logic (UI-independent, used by tests). Returns paths, transcripts and optional metrics.

    ``use_cs`` applies THE ClearSpeechNet (``app_clearspeech_net`` in the config, v4). Archived versions
    (clearspeech_net, clearspeech_net_asr, clearspeech_net_v3) can still be passed as ``cs_method``.
    """
    if not audio_path:
        raise ValueError("Please upload or record an audio file.")
    if language not in ("en", "ar"):
        raise ValueError("Language must be 'en' or 'ar'.")
    transcriber = transcriber or _transcriber()
    enhancer_factory = enhancer_factory or _enhancer
    audio = read_upload(audio_path)
    out_dir = Path(out_dir or tempfile.mkdtemp(prefix="clearspeech_"))
    versions = {"Original": (audio, 0.0, str(audio_path))}
    for flag, method, key, label in ((use_sg, "spectral_gating", "spectral_gating", "Spectral gating"),
                                     (use_df, "deepfilternet2", "deepfilternet2", "DeepFilterNet2"),
                                     (use_cs, cs_method or app_clearspeech_net(), "clearspeech_net",
                                      OURS_LABEL)):
        if flag:
            enhanced, t = timed_enhance(enhancer_factory(method, language), audio, SR)
            path = save_audio(out_dir / f"{key}.wav", enhanced)
            versions[label] = (enhanced, t, str(path))

    reference = (reference or "").strip()
    normalize = get_normalizer(language, _cfg()["evaluation"]["normalization"].get(language, {}))
    rows, audio_paths = [], {}
    roles = getattr(transcriber, "supports_roles", False)
    # baselines first, ours last: at most one recognizer swap per request on the 4 GB GPU
    for label, (sig, enh_t, path) in versions.items():
        role = "ours" if label == OURS_LABEL else "baseline"
        kw = {"role": role} if roles else {}
        # length cap + repetition-loop detection and one retry (web app only, src/asr_guard.py)
        res = guarded_transcribe(transcriber, sig, audio_path=path, language=language, role=kw.get("role"))
        audio_paths[label] = path
        row = {"Version": label, "ASR": asr_name(language, role) if roles else None,
               "Transcript": res.text if res.ok else f"[error] {res.error}",
               "Enhancement time (s)": round(enh_t, 3),
               "ASR time (s)": round(res.inference_time_s, 3) if res.ok else None}
        loop = getattr(res, "loop", None)
        if loop is not None and loop.looped:
            retry_loop = getattr(res, "retry_loop", None)
            row["Repetition"] = {"detected": True, "retried": bool(getattr(res, "retried", False)),
                                 "first_pass": loop.as_dict(),
                                 "first_pass_text": getattr(res, "first_pass_text", None),
                                 "retry_still_looped": bool(retry_loop and retry_loop.looped)}
        if reference and res.ok:
            s = score_utterance(normalize(reference), normalize(res.text))
            row.update({"WER": round(s.wer * 100, 2), "CER": round(s.cer * 100, 2)})
        rows.append(row)
    warnings = []
    window = None
    if OURS_LABEL in versions and hasattr(transcriber, "window_s"):
        window = transcriber.window_s(language, "ours") if roles else transcriber.window_s(language)
    if window and len(audio) / SR > window:
        warnings.append({"code": "asr_window", "seconds": round(len(audio) / SR, 1), "window_s": window})
    return {"rows": rows, "audio_paths": audio_paths, "has_reference": bool(reference),
            "duration_s": len(audio) / SR, "warnings": warnings,
            "asr": {"baseline": asr_name(language, "baseline"), "ours": asr_name(language, "ours")}}


def build_ui():
    import gradio as gr

    def _run(audio_path, lang_label, use_sg, use_df, use_cs, reference):
        try:
            t0 = time.perf_counter()
            res = analyze(audio_path, LANGUAGE_CHOICES[lang_label], use_sg, use_df, reference, use_cs=use_cs)
        except (ValueError, AudioLoadError) as exc:
            raise gr.Error(str(exc))
        table = pd.DataFrame([{k: v for k, v in r.items() if k != "Repetition"} for r in res["rows"]])
        note = (f"Recognizers: baselines {res['asr']['baseline']}, ours {res['asr']['ours']}. Processed {res['duration_s']:.1f} s of audio in "
                f"{time.perf_counter() - t0:.1f} s. "
                + ("WER/CER computed against your reference transcript (after language-specific normalization)."
                   if res["has_reference"] else
                   "No reference transcript provided, so no accuracy metrics are shown."))
        for w in res["warnings"]:
            if w["code"] == "asr_window":
                note += (f" Warning: the recording is {w['seconds']:.0f} s long; ClearSpeech ASR (ours) transcribes only "
                         f"the first {w['window_s']:.0f} s. Cut longer recordings into shorter clips.")
        for r in res["rows"]:
            rep = r.get("Repetition")
            if rep:
                note += (f" {r['Version']}: repetition detected (hallucination); "
                         + ("shown transcript is a retry with temperature fallback." if rep["retried"] else "no retry was possible."))
        ap = res["audio_paths"]
        return ap.get("Spectral gating"), ap.get("DeepFilterNet2"), ap.get("ClearSpeechNet (ours)"), table, note

    with gr.Blocks(title="ClearSpeech") as demo:
        gr.Markdown("# ClearSpeech\nBaselines (original, spectral gating, DeepFilterNet2) are transcribed by a frozen "
                    "Whisper Small. Ours: ClearSpeechNet + Whisper Small in English, ClearSpeechNet + ClearSpeech ASR (our "
                    "Egyptian Arabic recognizer, Whisper Large-v3 Turbo fine-tuned with LoRA) in Arabic. "
                    "Upload a recording, pick its language, and compare transcripts.")
        with gr.Row():
            with gr.Column():
                audio_in = gr.Audio(label="Original recording (listen here)", type="filepath",
                                    sources=["upload", "microphone"])
                lang = gr.Radio(list(LANGUAGE_CHOICES), value="English", label="Language")
                use_sg = gr.Checkbox(value=True, label="Apply spectral gating")
                use_df = gr.Checkbox(value=True, label="Apply DeepFilterNet2")
                use_cs = gr.Checkbox(value=False, label="Apply ClearSpeechNet (our model)")
                ref = gr.Textbox(label="Reference transcript (optional, enables WER/CER)", lines=3)
                btn = gr.Button("Transcribe", variant="primary")
            with gr.Column():
                sg_out = gr.Audio(label="Spectral gating output", type="filepath", interactive=False)
                df_out = gr.Audio(label="DeepFilterNet2 output", type="filepath", interactive=False)
                cs_out = gr.Audio(label="ClearSpeechNet output", type="filepath", interactive=False)
        table = gr.Dataframe(label="Transcripts", wrap=True)
        note = gr.Markdown()
        btn.click(_run, [audio_in, lang, use_sg, use_df, use_cs, ref], [sg_out, df_out, cs_out, table, note])
    return demo


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    build_ui().launch()


if __name__ == "__main__":
    main()
