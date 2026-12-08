"""ClearSpeech bilingual Gradio demo (English / Arabic).

Upload a recording, choose the language, and compare Whisper Small transcripts of the
original audio, spectral-gated audio and DeepFilterNet2-enhanced audio. WER/CER are shown
only when the user supplies a reference transcript - never for arbitrary uploads.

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
    """English -> Whisper Small, Arabic -> ECHO C-T (built lazily, one on the GPU at a time)."""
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


def analyze(audio_path: str | None, language: str, use_sg: bool = True, use_df: bool = True,
            reference: str = "", transcriber=None, enhancer_factory=None, out_dir: str | None = None,
            use_cs: bool = False, use_cs_asr: bool = False, use_v3: bool = False, use_v4: bool = False) -> dict:
    """Core demo logic (UI-independent, used by tests). Returns paths, transcripts and optional metrics."""
    if not audio_path:
        raise ValueError("Please upload or record an audio file.")
    if language not in ("en", "ar"):
        raise ValueError("Language must be 'en' or 'ar'.")
    transcriber = transcriber or _transcriber()
    enhancer_factory = enhancer_factory or _enhancer
    audio = read_upload(audio_path)
    out_dir = Path(out_dir or tempfile.mkdtemp(prefix="clearspeech_"))
    versions = {"Original": (audio, 0.0, str(audio_path))}
    for flag, method, label in ((use_sg, "spectral_gating", "Spectral gating"),
                                (use_df, "deepfilternet2", "DeepFilterNet2"),
                                (use_cs, "clearspeech_net", "ClearSpeechNet (ours)"),
                                (use_cs_asr, "clearspeech_net_asr", "ClearSpeechNet-ASR (ours, v2)"),
                                (use_v3, "clearspeech_net_v3", "ClearSpeechNet v3 (ours)"),
                                (use_v4, "clearspeech_net_v4", "ClearSpeechNet v4 (ours)")):
        if flag:
            enhanced, t = timed_enhance(enhancer_factory(method, language), audio, SR)
            path = save_audio(out_dir / f"{method}.wav", enhanced)
            versions[label] = (enhanced, t, str(path))

    reference = (reference or "").strip()
    normalize = get_normalizer(language, _cfg()["evaluation"]["normalization"].get(language, {}))
    rows, audio_paths = [], {}
    for label, (sig, enh_t, path) in versions.items():
        res = transcriber.transcribe_array(sig, audio_path=path, language=language)
        audio_paths[label] = path
        row = {"Version": label, "Transcript": res.text if res.ok else f"[error] {res.error}",
               "Enhancement time (s)": round(enh_t, 3),
               "ASR time (s)": round(res.inference_time_s, 3) if res.ok else None}
        if reference and res.ok:
            s = score_utterance(normalize(reference), normalize(res.text))
            row.update({"WER": round(s.wer * 100, 2), "CER": round(s.cer * 100, 2)})
        rows.append(row)
    warnings = []
    window = transcriber.window_s(language) if hasattr(transcriber, "window_s") else None
    if window and len(audio) / SR > window:
        warnings.append({"code": "asr_window", "seconds": round(len(audio) / SR, 1), "window_s": window})
    return {"rows": rows, "audio_paths": audio_paths, "has_reference": bool(reference),
            "duration_s": len(audio) / SR, "warnings": warnings}


def build_ui():
    import gradio as gr

    def _run(audio_path, lang_label, use_sg, use_df, use_cs, use_v3, use_v4, reference):
        try:
            t0 = time.perf_counter()
            res = analyze(audio_path, LANGUAGE_CHOICES[lang_label], use_sg, use_df, reference, use_cs=use_cs,
                          use_v3=use_v3, use_v4=use_v4)
        except (ValueError, AudioLoadError) as exc:
            raise gr.Error(str(exc))
        table = pd.DataFrame(res["rows"])
        note = (f"Processed {res['duration_s']:.1f} s of audio in {time.perf_counter() - t0:.1f} s. "
                + ("WER/CER computed against your reference transcript (after language-specific normalization)."
                   if res["has_reference"] else
                   "No reference transcript provided, so no accuracy metrics are shown."))
        ap = res["audio_paths"]
        return (ap.get("Spectral gating"), ap.get("DeepFilterNet2"), ap.get("ClearSpeechNet (ours)"),
                ap.get("ClearSpeechNet v3 (ours)"), ap.get("ClearSpeechNet v4 (ours)"), table, note)

    with gr.Blocks(title="ClearSpeech") as demo:
        gr.Markdown("# ClearSpeech\nSpeech enhancement before Whisper Small - English & Arabic. "
                    "Upload a recording, pick its language, and compare transcripts.")
        with gr.Row():
            with gr.Column():
                audio_in = gr.Audio(label="Original recording (listen here)", type="filepath",
                                    sources=["upload", "microphone"])
                lang = gr.Radio(list(LANGUAGE_CHOICES), value="English", label="Language")
                use_sg = gr.Checkbox(value=True, label="Apply spectral gating")
                use_df = gr.Checkbox(value=True, label="Apply DeepFilterNet2")
                use_cs = gr.Checkbox(value=False, label="Apply ClearSpeechNet v1 (our model)")
                use_v3 = gr.Checkbox(value=False, label="Apply ClearSpeechNet v3 (our model, 50 h)")
                use_v4 = gr.Checkbox(value=False, label="Apply ClearSpeechNet v4 (our model, 50 h, ASR-aware)")
                ref = gr.Textbox(label="Reference transcript (optional, enables WER/CER)", lines=3)
                btn = gr.Button("Transcribe", variant="primary")
            with gr.Column():
                sg_out = gr.Audio(label="Spectral gating output", type="filepath", interactive=False)
                df_out = gr.Audio(label="DeepFilterNet2 output", type="filepath", interactive=False)
                cs_out = gr.Audio(label="ClearSpeechNet v1 output", type="filepath", interactive=False)
                v3_out = gr.Audio(label="ClearSpeechNet v3 output", type="filepath", interactive=False)
                v4_out = gr.Audio(label="ClearSpeechNet v4 output", type="filepath", interactive=False)
        table = gr.Dataframe(label="Transcripts", wrap=True)
        note = gr.Markdown()
        btn.click(_run, [audio_in, lang, use_sg, use_df, use_cs, use_v3, use_v4, ref],
                  [sg_out, df_out, cs_out, v3_out, v4_out, table, note])
    return demo


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    build_ui().launch()


if __name__ == "__main__":
    main()
