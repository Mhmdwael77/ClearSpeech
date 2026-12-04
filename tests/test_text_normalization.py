import pytest

from src.text_normalization import ArabicNormalizer, get_normalizer, normalize_english


@pytest.mark.parametrize("raw, expected", [
    ("HE WAS IN A FEVERED STATE", "he was in a fevered state"),
    ("Hello, world!  How are   you?", "hello world how are you"),
    ("His wife’s action", "his wife's action"),
    ("'Quoted' text", "quoted text"),
    ("well-known fact.", "well known fact"),
    ("maturity—a child", "maturity a child"),
    ("  \t  ", ""),
])
def test_english(raw, expected):
    assert normalize_english(raw) == expected


def test_arabic_default_pipeline():
    norm = get_normalizer("ar")
    # diacritics + tatweel + Arabic punctuation removed, whitespace collapsed
    assert norm("لم يبدُ لي ذلك منطقياً؛ بالتأكيد   لم يكن عادلاً.") == "لم يبد لي ذلك منطقيا بالتأكيد لم يكن عادلا"
    assert norm("العـــربية") == "العربية"
    assert norm("ماذا؟ «نعم»، حسناً") == "ماذا نعم حسنا"
    assert norm("عام ٢٠٢٤") == "عام 2024"


def test_arabic_spelling_forms_not_merged_by_default():
    norm = ArabicNormalizer()
    assert norm("أحمد إلى آخر مدرسة مستشفى") == "أحمد إلى آخر مدرسة مستشفى"
    assert norm("أحمد") != norm("احمد")


def test_arabic_optional_merges():
    norm = ArabicNormalizer(normalize_alef=True, normalize_alef_maqsura=True, normalize_taa_marbuta=True)
    assert norm("أحمد إلى آخر مدرسة") == "احمد الي اخر مدرسه"


def test_arabic_keep_diacritics_option_does_not_strip_them_as_punctuation():
    norm = ArabicNormalizer(remove_diacritics=False)
    assert norm("يبدُ، منطقياً") == "يبدُ منطقياً"


def test_arabic_presentation_forms_nfkc():
    # U+FEFB (lam-alef ligature) -> U+0644 U+0627
    assert ArabicNormalizer()("ﻻ") == "لا"


def test_unknown_language():
    with pytest.raises(ValueError):
        get_normalizer("fr")
