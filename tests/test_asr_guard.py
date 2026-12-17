"""Repetition-loop guard of the web app (src/asr_guard.py), with synthetic looped transcripts."""
import numpy as np

from src.asr_guard import (MAX_TOKENS, check_loop, compression_ratio, guarded_transcribe, longest_repeat,
                           max_tokens_for)
from src.asr_router import LanguageRoutedTranscriber
from src.whisper_baseline import DecodingConfig, TranscriptionResult, WhisperTranscriber

LOOPED = "قال لي " + " ".join(["الهواري"] * 60) + " the meeting"
CLEAN_AR = "قال لي الهواري إن الاجتماع اتأجل لبكرة الصبح the meeting"
CLEAN_EN = "the quick brown fox jumps over the lazy dog and then runs back home before dark"


def test_detects_word_loop_and_ngram_loop():
    chk = check_loop(LOOPED)
    assert chk.looped and chk.max_repeats == 60 and chk.repeated == "الهواري"
    assert chk.compression_ratio > 2.4
    count, phrase = longest_repeat("I said " + "thank you very " * 7 + "much")
    assert count == 7 and phrase == "thank you very"
    # six repeats of a bigram, too short for the compression ratio alone
    short = "ok " + "go now " * 6
    assert compression_ratio(short) < 2.4 and check_loop(short).looped


def test_no_false_positive_on_normal_speech():
    for text in (CLEAN_AR, CLEAN_EN, "لا لا لا مش كده", "", "very very very very very good"):
        assert not check_loop(text).looped, text


def test_length_cap_scales_with_duration():
    assert max_tokens_for(12.0) == 140  # a 12 s clip cannot produce hundreds of tokens
    assert max_tokens_for(1.0) == 30
    assert max_tokens_for(0.0) == 20
    assert max_tokens_for(29.0) == MAX_TOKENS and max_tokens_for(600.0) == MAX_TOKENS


class _LoopingBackend:
    """Loops on the capped first pass; the retry (or the Nth retry) is clean."""
    supports_overrides = True

    def __init__(self, clean_after=1, text_loop=LOOPED, text_clean=CLEAN_AR):
        self.calls, self.clean_after, self.loop, self.clean = [], clean_after, text_loop, text_clean

    def cap_options(self, max_tokens, language=None):
        return {"max_new_tokens": max_tokens}

    def retry_schedule(self, max_tokens, language=None):
        return [{"temperature": t, "no_repeat_ngram_size": 3, "max_new_tokens": max_tokens} for t in (0.2, 0.4, 0.6)]

    def transcribe_array(self, audio, audio_path="<array>", language=None, overrides=None):
        self.calls.append(overrides)
        retries = len(self.calls) - 1
        text = self.clean if retries >= self.clean_after else self.loop
        return TranscriptionResult(audio_path=audio_path, text=text, inference_time_s=1.0, audio_duration_s=12.0)


def test_loop_triggers_one_retry_with_temperature_fallback():
    audio = np.zeros(16000 * 12, dtype=np.float32)
    b = _LoopingBackend(clean_after=1)
    res = guarded_transcribe(b, audio, language="ar")
    assert res.text == CLEAN_AR and res.retried and res.first_pass_text == LOOPED
    assert res.loop.looped and not res.retry_loop.looped
    assert b.calls[0] == {"max_new_tokens": 140}  # capped first pass
    assert b.calls[1]["temperature"] == 0.2 and b.calls[1]["no_repeat_ngram_size"] == 3
    assert len(b.calls) == 2 and res.inference_time_s == 2.0  # stops at the first clean retry


def test_retry_walks_temperatures_and_flags_if_still_looped():
    audio = np.zeros(16000 * 12, dtype=np.float32)
    b = _LoopingBackend(clean_after=3)
    res = guarded_transcribe(b, audio, language="ar")
    assert [c["temperature"] for c in b.calls[1:]] == [0.2, 0.4, 0.6] and res.text == CLEAN_AR
    b = _LoopingBackend(clean_after=99)
    res = guarded_transcribe(b, audio, language="ar")
    assert res.retried and res.retry_loop.looped  # UI shows "retry still repeats"


def test_clean_first_pass_is_not_retried():
    b = _LoopingBackend(clean_after=0, text_clean=CLEAN_EN)
    res = guarded_transcribe(b, np.zeros(16000, dtype=np.float32), language="en")
    assert res.text == CLEAN_EN and not res.retried and len(b.calls) == 1


def test_router_passes_caps_and_retries_through_roles():
    small, asr = _LoopingBackend(), _LoopingBackend()
    r = LanguageRoutedTranscriber({"whisper_small": lambda: small, "clearspeech_asr": lambda: asr}, exclusive_gpu=False,
                                  routes={"baseline": {"en": "whisper_small", "ar": "whisper_small"},
                                          "ours": {"en": "whisper_small", "ar": "clearspeech_asr"}})
    audio = np.zeros(16000 * 12, dtype=np.float32)
    for role, backend in (("baseline", small), ("ours", asr)):
        res = guarded_transcribe(r, audio, language="ar", role=role)
        assert res.retried and res.text == CLEAN_AR and backend.calls[0] == {"max_new_tokens": 140}


def test_app_marks_looped_rows(tmp_path):
    from src.app import analyze
    from src.audio_io import save_audio

    b = _LoopingBackend(clean_after=1)
    tone = 0.1 * np.sin(2 * np.pi * 220 * np.arange(16000 * 2) / 16000)
    path = save_audio(tmp_path / "clip.wav", tone.astype(np.float32))
    res = analyze(str(path), "ar", use_sg=False, use_df=False, transcriber=b, reference=CLEAN_AR,
                  out_dir=str(tmp_path))
    row = res["rows"][0]
    assert row["Transcript"] == CLEAN_AR and row["WER"] == 0.0
    rep = row["Repetition"]
    assert rep["detected"] and rep["retried"] and not rep["retry_still_looped"]
    assert rep["first_pass"]["repeated"] == "الهواري" and rep["first_pass_text"] == LOOPED


def test_experiment_decoding_is_unchanged():
    """The guard must not leak into the experiments: default Whisper options carry no cap or fallback."""
    t = WhisperTranscriber.__new__(WhisperTranscriber)
    t.decoding, t.fp16 = DecodingConfig(), False
    opts = t.decode_options("ar")
    assert "sample_len" not in opts and opts["temperature"] == 0.0 and opts["beam_size"] == 5
    assert t.cap_options(140) == {"sample_len": 140}
    retry = t.retry_schedule(140)[0]
    assert retry["temperature"][0] == 0.2 and retry["condition_on_previous_text"] is False
