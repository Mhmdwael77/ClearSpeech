import numpy as np
import pytest
import soundfile as sf

from src.audio_io import AudioLoadError, load_audio, resample
from src.dataset import (Utterance, audit_separation, load_common_voice, load_fleurs, load_librispeech,
                         read_manifest, select_balanced, write_manifest)


def _make_librispeech(root, split="dev-clean"):
    layout = {("84", "121123"): ["0000", "0001"], ("174", "50561"): ["0000"]}
    for (spk, chap), idxs in layout.items():
        d = root / split / spk / chap
        d.mkdir(parents=True)
        lines = []
        for i in idxs:
            uid = f"{spk}-{chap}-{i}"
            sf.write(d / f"{uid}.wav", np.zeros(1600, dtype=np.float32), 16000)
            lines.append(f"{uid} TEXT FOR {uid} WITH IT'S APOSTROPHE")
        (d / f"{spk}-{chap}.trans.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def test_librispeech_fields_and_order(tmp_path):
    utts = load_librispeech(_make_librispeech(tmp_path), "dev-clean")
    assert [u.utterance_id for u in utts] == ["174-50561-0000", "84-121123-0000", "84-121123-0001"]
    u = utts[1]
    assert (u.speaker_id, u.chapter_id, u.language, u.dataset) == ("84", "121123", "en", "librispeech")
    assert u.reference_text == "TEXT FOR 84-121123-0000 WITH IT'S APOSTROPHE"


def test_librispeech_errors(tmp_path):
    with pytest.raises(ValueError):
        load_librispeech(tmp_path, "not-a-split")
    with pytest.raises(FileNotFoundError):
        load_librispeech(tmp_path, "dev-other")


def _make_common_voice(root):
    (root / "clips").mkdir(parents=True)
    hdr = "client_id\tpath\tsentence\tup_votes\tdown_votes\tage\tgender\n"
    rows = [("spkA", "c1.mp3", "مرحبا بكم"), ("spkA", "c2.mp3", "جملة ثانية"), ("spkB", "c3.mp3", "غير مصدق")]
    (root / "dev.tsv").write_text(hdr + "".join(f"{c}\t{p}\t{s}\t2\t0\t\t\n" for c, p, s in rows), encoding="utf-8")
    (root / "validated.tsv").write_text(hdr + "".join(f"{c}\t{p}\t{s}\t2\t0\t\t\n" for c, p, s in rows[:2]),
                                        encoding="utf-8")
    return root


def test_common_voice_uses_validated_clips_and_client_ids(tmp_path):
    utts = load_common_voice(_make_common_voice(tmp_path), "dev")
    assert [u.utterance_id for u in utts] == ["c1", "c2"]            # c3 not validated
    assert {u.speaker_id for u in utts} == {"spkA"}
    assert utts[0].reference_text == "مرحبا بكم" and utts[0].dataset == "common_voice"
    with pytest.raises(FileNotFoundError):
        load_common_voice(tmp_path, "test")


def test_fleurs_loader(tmp_path):
    (tmp_path / "dev").mkdir()
    sf.write(tmp_path / "dev" / "111.wav", np.zeros(16000, np.float32), 16000)
    (tmp_path / "dev.tsv").write_text(
        "7\t111.wav\tنص، أصلي.\tنص أصلي\tن ص |\t16000\tFEMALE\n"
        "8\t222.wav\tمفقود\tمفقود\tx\t16000\tMALE\n", encoding="utf-8")
    utts = load_fleurs(tmp_path, "dev")
    assert len(utts) == 1                                           # missing audio skipped
    u = utts[0]
    assert u.reference_text == "نص، أصلي." and u.speaker_id == "" and u.chapter_id == "7"


def _utts(n_spk=5, per=4):
    return [Utterance(f"s{s}-{i}", f"s{s}", f"s{s}-{i}.wav", "x", duration_s=5.0)
            for s in range(n_spk) for i in range(per)]


def test_select_balanced_is_seeded_and_capped():
    a = select_balanced(_utts(), 8, max_per_group=2, seed=0)
    assert a == select_balanced(_utts(), 8, max_per_group=2, seed=0)
    assert len(a) == 8
    counts = {}
    for u in a:
        counts[u.speaker_id] = counts.get(u.speaker_id, 0) + 1
    assert max(counts.values()) <= 2
    assert a != select_balanced(_utts(), 8, max_per_group=2, seed=1)


def test_manifest_roundtrip_preserves_transcripts(tmp_path):
    utts = [Utterance("u1", "", tmp_path / "a.wav", "نصٌّ، مع تشكيل.", language="ar", dataset="fleurs",
                      split="dev", chapter_id="9", duration_s=1.5, sample_rate=16000)]
    back = read_manifest(write_manifest(utts, tmp_path / "m.csv"))
    assert back[0].reference_text == "نصٌّ، مع تشكيل." and back[0].duration_s == 1.5


def test_audit_separation_detects_overlap():
    dev = [Utterance("a", "s1", "a.wav", "x"), Utterance("b", "s2", "b.wav", "x")]
    test = [Utterance("c", "s2", "c.wav", "x")]
    res = audit_separation(dev, test)
    assert res["speaker_overlap"] == ["s2"] and res["passed"] is False
    assert audit_separation(dev[:1], test)["passed"] is True


def test_load_audio_resamples_and_downmixes(tmp_path):
    p = tmp_path / "stereo44k.wav"
    sf.write(p, np.random.default_rng(0).uniform(-0.1, 0.1, (44100, 2)).astype(np.float32), 44100)
    audio = load_audio(p)
    assert audio.ndim == 1 and audio.dtype == np.float32 and abs(len(audio) - 16000) <= 1
    assert len(resample(audio, 16000, 48000)) == 48000


@pytest.mark.parametrize("make", ["missing", "corrupt", "empty", "unsupported", "directory"])
def test_load_audio_invalid_files(tmp_path, make):
    p = {"missing": tmp_path / "nope.wav", "corrupt": tmp_path / "c.wav", "empty": tmp_path / "e.wav",
         "unsupported": tmp_path / "a.aac", "directory": tmp_path / "d.wav"}[make]
    if make == "corrupt":
        p.write_bytes(b"this is not a wav file")
    elif make == "empty":
        sf.write(p, np.zeros(0, dtype=np.float32), 16000)
    elif make == "unsupported":
        p.write_bytes(b"\x00" * 10)
    elif make == "directory":
        p.mkdir()
    with pytest.raises(AudioLoadError):
        load_audio(p)
