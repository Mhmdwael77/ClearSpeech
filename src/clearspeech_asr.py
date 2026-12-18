"""ClearSpeech ASR: our Egyptian Arabic recognizer, used for Arabic in the web app and the Gradio demo.

ClearSpeech ASR is Whisper Large-v3 Turbo fine-tuned with a LoRA adapter (rank 16) on Egyptian
Arabic diary recordings and MGB-3. It is loaded and decoded exactly as the adapter's original
``transcribe.py`` does: base model at a pinned revision + ``PeftModel.from_pretrained(adapter)
.merge_and_unload()``, float16 on GPU; decoding language="ar", task="transcribe", num_beams=5,
do_sample=False, no timestamps, one 30 s window (longer audio is cut off).

The adapter lives in ``models/clearspeech_asr/adapter/`` and is git-ignored: its README forbids publishing
or uploading it. The base model is downloaded from Hugging Face into ``$CLEARSPEECH_DATA_DIR/hf_cache``
(outside the synced project folder) when the data directory is set.

The interface matches :class:`src.whisper_baseline.WhisperTranscriber` (``transcribe_array``,
``transcribe_file``, ``detect_language``, ``describe``), so the app can route by language.
All result tables in this project were measured with Whisper Small, not with this model.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import numpy as np
import torch

from .audio_io import AudioLoadError, duration_seconds, load_audio
from .whisper_baseline import TranscriptionResult, resolve_device

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
BASE = "openai/whisper-large-v3-turbo"
REVISION = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
ADAPTER = ROOT / "models" / "clearspeech_asr" / "adapter"
# Exactly the SETTINGS of the adapter's original transcribe.py.
SETTINGS = {"language": "ar", "task": "transcribe", "num_beams": 5, "do_sample": False, "return_timestamps": False}
RATE, WINDOW_S = 16000, 30


def default_cache_dir() -> str | None:
    """Hugging Face cache for the base model: under the data root when it is set, else HF's default."""
    root = os.environ.get("CLEARSPEECH_DATA_DIR")
    return str(Path(root) / "hf_cache") if root else None


def adapter_available(adapter_dir: str | Path = ADAPTER) -> bool:
    d = Path(adapter_dir)
    return (d / "adapter_config.json").is_file() and (d / "adapter_model.safetensors").is_file()


class ClearSpeechASRTranscriber:
    """Whisper Large-v3 Turbo + our Egyptian Arabic LoRA adapter (merged). Arabic only."""

    language = "ar"
    window_s = WINDOW_S
    # Web-app hooks (src/asr_guard.py). Without ``overrides`` decoding is exactly the original SETTINGS.
    supports_overrides = True

    def __init__(self, adapter_dir: str | Path = ADAPTER, base: str = BASE, revision: str = REVISION,
                 device: str = "auto", cache_dir: str | None = None, warmup: bool = True,
                 extra_adapter: str | Path | None = None):
        """``extra_adapter`` (optional, experiments only): a second LoRA merged on top of the first,
        e.g. the encoder-only noise-robust adapter of scripts/train_clearspeech_asr_encoder_distill.py."""
        from peft import PeftModel
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.adapter_dir = Path(adapter_dir)
        if not adapter_available(self.adapter_dir):
            raise FileNotFoundError(f"ClearSpeech ASR adapter not found in {self.adapter_dir} "
                                    "(copy the model's source adapter/ folder there; it is never committed)")
        self.base, self.revision = base, revision
        self.cache_dir = cache_dir if cache_dir is not None else default_cache_dir()
        self.device = resolve_device(device)
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        logger.info("Loading ClearSpeech ASR (%s@%s + %s) on %s, %s", base, revision[:8], self.adapter_dir,
                    self.device, self.dtype)
        # Same calls as the original transcribe.py load_model().
        self.processor = WhisperProcessor.from_pretrained(base, revision=revision, cache_dir=self.cache_dir)
        model = WhisperForConditionalGeneration.from_pretrained(base, revision=revision, torch_dtype=self.dtype,
                                                                cache_dir=self.cache_dir)
        model = PeftModel.from_pretrained(model, str(self.adapter_dir)).merge_and_unload()
        self.extra_adapter = Path(extra_adapter) if extra_adapter else None
        if self.extra_adapter is not None:
            model = PeftModel.from_pretrained(model, str(self.extra_adapter)).merge_and_unload()
        self.model = model.to(self.device).eval()
        for p in self.model.parameters():  # inference only
            p.requires_grad_(False)
        if warmup:  # CUDA initialisation is not charged to the first file
            self._transcribe_array(np.zeros(RATE, dtype=np.float32))

    # ------------------------------------------------------------------ #
    def decode_options(self, language: str | None = None) -> dict:
        language = language or self.language
        if language != "ar":
            raise ValueError("ClearSpeech ASR is an Arabic model; route other languages to Whisper Small")
        return dict(SETTINGS)

    def _sync(self) -> None:
        if self.device == "cuda":
            torch.cuda.synchronize()

    def cap_options(self, max_tokens: int, language: str | None = None) -> dict:
        """Web app: cap generated tokens (beam 5 is kept)."""
        return {"max_new_tokens": int(max_tokens)}

    def retry_schedule(self, max_tokens: int, language: str | None = None) -> list[dict]:
        """Web app, after a repetition loop: sampled retries at rising temperature, with no repeated trigrams."""
        from .asr_guard import RETRY_TEMPERATURES
        return [{"do_sample": True, "temperature": t, "num_beams": 1, "no_repeat_ngram_size": 3,
                 "max_new_tokens": int(max_tokens), "seed": 0} for t in RETRY_TEMPERATURES]

    @torch.no_grad()
    def _transcribe_array(self, audio: np.ndarray, overrides: dict | None = None) -> str:
        # Same as the original transcribe(): the feature extractor pads/cuts to one 30 s window.
        settings = dict(SETTINGS)
        if overrides:
            overrides = dict(overrides)
            seed = overrides.pop("seed", None)
            if seed is not None:  # sampled retries stay repeatable
                torch.manual_seed(seed)
            settings.update(overrides)
        feats = self.processor(audio, sampling_rate=RATE, return_tensors="pt").input_features
        ids = self.model.generate(input_features=feats.to(self.device, self.dtype), **settings)
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    def transcribe_array(self, audio: np.ndarray, audio_path: str = "<array>",
                         language: str | None = None, overrides: dict | None = None) -> TranscriptionResult:
        res = TranscriptionResult(audio_path=audio_path, audio_duration_s=duration_seconds(audio))
        try:
            self.decode_options(language)  # validate language before timing
            self._sync()
            start = time.perf_counter()
            text = self._transcribe_array(np.asarray(audio, dtype=np.float32), overrides)
            self._sync()
            res.inference_time_s = time.perf_counter() - start
            res.text = text
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            res.error = f"CUDA out of memory: {exc}"
        except Exception as exc:  # keep batch runs alive; error is recorded per file
            res.error = f"{type(exc).__name__}: {exc}"
        if res.error:
            logger.error("ClearSpeech ASR transcription failed for %s: %s", audio_path, res.error)
        return res

    def transcribe_file(self, path: str | Path, language: str | None = None) -> TranscriptionResult:
        try:
            audio = load_audio(path)
        except AudioLoadError as exc:
            return TranscriptionResult(audio_path=str(path), error=f"AudioLoadError: {exc}")
        return self.transcribe_array(audio, audio_path=str(path), language=language)

    @torch.no_grad()
    def detect_language(self, audio: np.ndarray, top_k: int = 3) -> dict:
        """Whisper-style language ID from the first decoder step (advisory, for UI warnings only)."""
        feats = self.processor(np.asarray(audio, dtype=np.float32), sampling_rate=RATE,
                               return_tensors="pt").input_features.to(self.device, self.dtype)
        gc = self.model.generation_config
        lang_to_id = gc.lang_to_id
        start = torch.tensor([[gc.decoder_start_token_id]], device=self.device)
        logits = self.model(input_features=feats, decoder_input_ids=start).logits[0, -1].float()
        ids = torch.tensor(list(lang_to_id.values()), device=self.device)
        probs = torch.softmax(logits[ids], dim=-1).cpu().numpy()
        codes = [t.strip("<|>") for t in lang_to_id]
        order = np.argsort(-probs)[:top_k]
        top = [{"language": codes[i], "probability": float(probs[i])} for i in order]
        return {"language": top[0]["language"], "probability": top[0]["probability"], "top": top}

    def unload(self) -> None:
        """Free GPU memory (used when the 4 GB GPU cannot hold both recognizers)."""
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def checkpoint_info(self) -> dict:
        """Same keys as WhisperTranscriber.checkpoint_info (used by src.experiment rows)."""
        extra = f"+{self.extra_adapter.parent.name}/{self.extra_adapter.name}" if self.extra_adapter else ""
        return {"checkpoint": f"clearspeech_asr:{self.adapter_dir.name}{extra}",
                "checkpoint_url": f"{self.base}@{self.revision} + {self.adapter_dir.as_posix()}",
                "checkpoint_sha256": ""}

    def describe(self) -> dict:
        import peft
        import transformers

        return {"model_name": "ClearSpeech ASR", "base_model": self.base, "base_revision": self.revision,
                "adapter": str(self.adapter_dir), "lora_rank": 16, "device": self.device,
                "dtype": str(self.dtype).replace("torch.", ""), "decoding": dict(SETTINGS), "window_s": WINDOW_S,
                "transformers_version": transformers.__version__, "peft_version": peft.__version__,
                "torch_version": torch.__version__}
