from pathlib import Path

import pytest

DATA = Path("data")
EN_MIX = DATA / "mixtures" / "mixtures_en_dev.csv"
AR_MIX = DATA / "mixtures" / "mixtures_ar_dev.csv"
needs_pilot_data = pytest.mark.skipif(
    not (EN_MIX.is_file() and AR_MIX.is_file()),
    reason="pilot data missing: run the data preparation scripts (see README)",
)


@pytest.fixture(scope="session")
def transcriber():
    from src.whisper_baseline import WhisperTranscriber

    return WhisperTranscriber("small", device="auto")


@pytest.fixture(scope="session")
def dfnet():
    from src.enhancement.deepfilternet import DeepFilterNet2Enhancer

    return DeepFilterNet2Enhancer()
