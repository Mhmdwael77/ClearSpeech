"""Language-specific text normalization, applied identically to references and hypotheses.

English (``normalize_english``)
  1. Unicode NFKC; curly apostrophes -> ``'``.
  2. Lower-case.
  3. Punctuation -> space (keeps letters, digits and word-internal apostrophes:
     ``wife's``, ``don't``; ``well-known`` -> ``well known``).
  4. Collapse whitespace.

Arabic (``ArabicNormalizer``) - every step is a documented, configurable switch:
  1. Unicode NFKC (maps Arabic presentation forms to base letters).
  2. Tatweel/kashida U+0640 removed            (``remove_tatweel``, default on).
  3. Diacritics removed: U+064B-U+065F (tanwin, harakat, shadda, sukun, ...),
     U+0670 dagger alef, Quranic marks U+06D6-U+06ED (``remove_diacritics``, default on).
  4. Arabic-Indic / Extended digits -> ASCII digits (``arabic_indic_digits_to_ascii``).
  5. Punctuation (Arabic ، ؛ ؟ « » ٪ and Latin) -> space (``remove_punctuation``).
  6. Optional orthographic merges, all OFF by default so distinct spelling
     forms are never merged silently: ``normalize_alef`` (أ إ آ ٱ -> ا),
     ``normalize_alef_maqsura`` (ى -> ي), ``normalize_taa_marbuta`` (ة -> ه).
  7. Latin characters lower-cased; whitespace collapsed.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Callable

_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "`": "'"})
_NON_WORD = re.compile(r"[^\w\s']|_")
_STRAY_APOSTROPHE = re.compile(r"(?<!\w)'|'(?!\w)")
_WHITESPACE = re.compile(r"\s+")


def normalize_english(text: str, remove_punctuation: bool = True) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_APOSTROPHES).lower()
    if remove_punctuation:
        text = _NON_WORD.sub(" ", text)
        text = _STRAY_APOSTROPHE.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()


# Backwards-compatible name used by the stage-1 baseline.
normalize_basic = normalize_english

TATWEEL = "ـ"
_DIACRITIC_RANGES = "ً-ٰٟۖ-ۭ"
_AR_DIACRITICS = re.compile(f"[{_DIACRITIC_RANGES}]")
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
# Punctuation = anything that is not a word char, whitespace or an Arabic diacritic
# (diacritics are combining marks, not matched by \w, and must survive when kept).
_AR_PUNCT = re.compile(f"[^\\w\\s{_DIACRITIC_RANGES}]|_")
_ALEF_VARIANTS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"})


@dataclass(frozen=True)
class ArabicNormalizer:
    remove_diacritics: bool = True
    remove_tatweel: bool = True
    normalize_alef: bool = False
    normalize_alef_maqsura: bool = False
    normalize_taa_marbuta: bool = False
    arabic_indic_digits_to_ascii: bool = True
    remove_punctuation: bool = True

    def __call__(self, text: str) -> str:
        text = unicodedata.normalize("NFKC", text)
        if self.remove_tatweel:
            text = text.replace(TATWEEL, "")
        if self.remove_diacritics:
            text = _AR_DIACRITICS.sub("", text)
        if self.arabic_indic_digits_to_ascii:
            text = text.translate(_AR_DIGITS)
        if self.remove_punctuation:
            text = _AR_PUNCT.sub(" ", text)
        if self.normalize_alef:
            text = text.translate(_ALEF_VARIANTS)
        if self.normalize_alef_maqsura:
            text = text.replace("ى", "ي")
        if self.normalize_taa_marbuta:
            text = text.replace("ة", "ه")
        return _WHITESPACE.sub(" ", text.lower()).strip()


def get_normalizer(language: str, options: dict | None = None) -> Callable[[str], str]:
    """Return the normalizer for ``language`` ('en' | 'ar' | 'whisper_en')."""
    options = dict(options or {})
    if language == "en":
        return lambda t: normalize_english(t, **options)
    if language == "ar":
        return ArabicNormalizer(**options)
    if language == "whisper_en":
        from whisper.normalizers import EnglishTextNormalizer

        norm = EnglishTextNormalizer()
        return lambda t: _WHITESPACE.sub(" ", norm(t)).strip()
    raise ValueError(f"No normalizer for language '{language}'")
