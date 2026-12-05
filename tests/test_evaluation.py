import math

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (ErrorCounts, bootstrap_ci, corpus_score, paired_bootstrap, relative_reduction,
                            score_utterance)
from src.report import build_report, compare_to_noisy, summarize, target_check
from src.text_normalization import normalize_english


def test_normalization_makes_reference_and_hypothesis_match():
    ref, hyp = "HE WOULD HAVE TO PAY HER THE MONEY", "He would have to pay her the money."
    assert score_utterance(normalize_english(ref), normalize_english(hyp)).wer == 0.0


def test_known_wer_and_counts():
    s = score_utterance("a b c d", "a x c d e")  # 1 sub, 1 ins over 4 words
    assert (s.words.substitutions, s.words.deletions, s.words.insertions) == (1, 0, 1)
    assert s.words.ref_length == 4 and s.wer == pytest.approx(0.5)


def test_known_deletion():
    s = score_utterance("the cat sat", "the sat")
    assert (s.words.substitutions, s.words.deletions, s.words.insertions) == (0, 1, 0)
    assert s.wer == pytest.approx(1 / 3)


def test_known_cer():
    s = score_utterance("abcd", "abxd")
    assert s.cer == pytest.approx(0.25) and s.chars.ref_length == 4


def test_arabic_wer_cer():
    s = score_utterance("لم يكن عادلا", "لم يكن عادل")
    assert s.wer == pytest.approx(1 / 3)
    assert s.chars.errors == 1


def test_empty_cases():
    assert score_utterance("one two three", "").words.deletions == 3
    assert score_utterance("", "").wer == 0.0
    assert math.isinf(ErrorCounts(insertions=2).rate)


def test_corpus_wer_is_count_weighted_not_mean_of_utterance_wers():
    short = score_utterance("a b", "a x")
    long = score_utterance("a b c d e f g h", "a b c d e f g h")
    corpus = corpus_score([short, long])
    assert corpus.wer == pytest.approx(1 / 10)
    assert corpus.wer != pytest.approx((short.wer + long.wer) / 2)


def test_relative_reduction_sign():
    assert relative_reduction(0.20, 0.15) == pytest.approx(0.25)
    assert relative_reduction(0.20, 0.30) == pytest.approx(-0.5)   # degradation preserved as negative
    assert math.isnan(relative_reduction(0.0, 0.1))


def test_bootstrap_ci_contains_estimate_and_is_deterministic():
    rng = np.random.default_rng(1)
    n = rng.integers(5, 30, 50)
    e = rng.binomial(n, 0.2)
    lo, hi = bootstrap_ci(e, n, 500, 0.95, seed=3)
    assert lo <= e.sum() / n.sum() <= hi
    assert (lo, hi) == bootstrap_ci(e, n, 500, 0.95, seed=3)


def test_paired_bootstrap():
    n = np.full(40, 10)
    base = np.full(40, 3)
    same = paired_bootstrap(base, base, n, 200)
    assert same.delta_wer == 0 and same.delta_ci == (0.0, 0.0)
    better = paired_bootstrap(base, base - 1, n, 200)
    assert better.relative_reduction == pytest.approx(1 / 3)
    assert better.delta_ci[1] < 0 and better.p_system_not_better == 0.0
    with pytest.raises(ValueError):
        paired_bootstrap(base, base[:-1], n, 10)


def _fake_rows(language="en"):
    rows = []
    for u in range(6):
        for cond, base_err in (("clean", 0), ("snr10", 2), ("snr0", 4)):
            for method, delta in (("none", 0), ("deepfilternet2", -1), ("spectral_gating", 1)):
                if cond == "clean" and method != "none":
                    continue
                err = max(base_err + delta, 0)
                rows.append(dict(language=language, dataset="x", part="dev", utterance_id=f"u{u}", condition=cond,
                                 method=method, noise_category="background" if cond != "clean" else "none",
                                 substitutions=err, deletions=0, insertions=0, reference_word_count=10,
                                 char_errors=err, reference_char_count=50, enhancement_time_s=0.1,
                                 asr_time_s=0.5, processing_time_s=0.6, audio_duration_s=5.0, status="ok"))
    return pd.DataFrame(rows)


def test_report_aggregation_and_target():
    df = _fake_rows()
    summ = summarize(df, ["condition", "method"], 100, 0.95, 0)
    row = summ[(summ.condition == "snr0") & (summ.method == "none")].iloc[0]
    assert row.wer == pytest.approx(0.4) and row.reference_words == 60
    comp = compare_to_noisy(df, 100, 0.95, 0)
    dfn = comp[(comp.condition == "snr0") & (comp.method == "deepfilternet2")].iloc[0]
    assert dfn.relative_wer_reduction == pytest.approx(0.25)
    sg = comp[(comp.condition == "snr10") & (comp.method == "spectral_gating")].iloc[0]
    assert sg.relative_wer_reduction == pytest.approx(-0.5)   # negative result kept
    tgt = target_check(comp).set_index("method")
    assert bool(tgt.loc["deepfilternet2", "meets_10pct_target"]) is True
    assert bool(tgt.loc["spectral_gating", "meets_10pct_target"]) is False


def test_languages_are_never_pooled():
    df = pd.concat([_fake_rows("en"), _fake_rows("ar")])
    with pytest.raises(ValueError):
        summarize(df, ["condition", "method"], 10, 0.95, 0)
    with pytest.raises(ValueError):
        compare_to_noisy(df, 10, 0.95, 0)


def test_build_report_writes_csv_md_and_figures(tmp_path):
    for lang in ("en", "ar"):
        _fake_rows(lang).to_csv(tmp_path / f"per_utterance_{lang}_dev.csv", index=False)
    cfg = {"seed": 0, "evaluation": {"bootstrap_samples": 50, "confidence": 0.95}}
    md = build_report(tmp_path, cfg)
    text = md.read_text(encoding="utf-8")
    assert "## English - dev" in text and "## Arabic - dev" in text
    for lang in ("en", "ar"):
        assert (tmp_path / "report" / f"{lang}_dev_summary.csv").is_file()
        assert (tmp_path / "report" / "figures" / f"wer_vs_snr_{lang}_dev.png").is_file()
    s = pd.read_csv(tmp_path / "report" / "en_dev_summary.csv")
    assert {"wer", "cer", "substitutions", "deletions", "insertions", "wer_ci_low", "total_rtf"} <= set(s.columns)


def test_holm_and_two_sided_p():
    from src.evaluation import holm_adjust
    adj = holm_adjust([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])
    n = np.full(40, 10)
    better = paired_bootstrap(np.full(40, 3), np.full(40, 2), n, 200)
    assert better.p_two_sided == 0.0 and better.as_dict()["significant"] is True
    same = paired_bootstrap(np.full(40, 3), np.full(40, 3), n, 200)
    assert same.p_two_sided == 1.0 and same.as_dict()["significant"] is False


def test_main_table_marks(tmp_path):
    from src.report import main_table, _main_table_md
    df = _fake_rows()
    summ = summarize(df, ["condition", "method"], 200, 0.95, 0)
    comp = compare_to_noisy(df, 200, 0.95, 0)
    assert {"p_holm", "significant_holm", "cer_delta_wer"} <= set(comp.columns)
    mt = main_table(summ, comp)
    md = _main_table_md(mt)
    assert "DeepFilterNet2" in md and "No enhancement" in md and "[" in md


def test_hallucination_flags_and_insertion_table():
    import pandas as pd
    from src.report import hallucination_flags, insertion_table, max_consecutive_repeats, sensitivity_exclusions

    assert max_consecutive_repeats("a b a b a b a b") == 4 and max_consecutive_repeats("a b c d") == 1
    rows = []
    for u in range(6):
        for m in ("none", "x"):
            loop = m == "x" and u == 0
            rows.append({"utterance_id": f"u{u}", "condition": "snr0", "method": m, "reference_word_count": 10,
                         "insertions": 12 if loop else 0, "language": "en",
                         "predicted_normalized": "yes " * 8 if loop else "one two three"})
    df = pd.DataFrame(rows)
    assert hallucination_flags(df).sum() == 1
    it = insertion_table(df, 200, 0.95, 0).set_index("method")
    assert it.loc["x", "n_hallucinated"] == 1 and it.loc["x", "n_new_hallucinated"] == 1
    assert it.loc["x", "delta_insertion_rate"] == 12 / 60 and it.loc["none", "insertion_rate"] == 0
    ex = sensitivity_exclusions(df)
    assert ex.to_dict("records") == [{"utterance_id": "u0", "condition": "snr0", "flagged_methods": "x"}]
