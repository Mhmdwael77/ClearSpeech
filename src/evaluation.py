"""WER/CER scoring, corpus aggregation, relative reduction and paired bootstrap CIs.

Per utterance, jiwer provides edit counts (S, D, I, hits H) on *normalized* text
(see ``src/text_normalization.py``). Corpus-level rates always come from
aggregated counts::

    WER = (sum S + sum D + sum I) / sum N_ref,   N_ref = S + D + H

never from the mean of utterance-level WERs. CER is the same over characters
(spaces count). Languages are scored separately - callers must never pool
English and Arabic counts.

Uncertainty: utterances are resampled with replacement (``B`` times, seeded);
the *same* resampled indices are used for both systems of a comparison
(paired bootstrap), and the 2.5/97.5 percentiles give the 95% CI.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import jiwer
import numpy as np

from .text_normalization import get_normalizer, normalize_basic  # noqa: F401  (re-export)


def _rate(errors: int, ref_len: int) -> float:
    if ref_len > 0:
        return errors / ref_len
    return 0.0 if errors == 0 else float("inf")


@dataclass(frozen=True)
class ErrorCounts:
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    hits: int = 0

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def ref_length(self) -> int:
        return self.substitutions + self.deletions + self.hits

    @property
    def rate(self) -> float:
        return _rate(self.errors, self.ref_length)

    def __add__(self, other: "ErrorCounts") -> "ErrorCounts":
        return ErrorCounts(
            self.substitutions + other.substitutions,
            self.deletions + other.deletions,
            self.insertions + other.insertions,
            self.hits + other.hits,
        )


@dataclass(frozen=True)
class UtteranceScore:
    words: ErrorCounts
    chars: ErrorCounts

    @property
    def wer(self) -> float:
        return self.words.rate

    @property
    def cer(self) -> float:
        return self.chars.rate


def _counts(out) -> ErrorCounts:
    return ErrorCounts(out.substitutions, out.deletions, out.insertions, out.hits)


def score_utterance(reference: str, hypothesis: str) -> UtteranceScore:
    """Score already-normalized ``reference`` vs ``hypothesis``."""
    if not reference and not hypothesis:
        return UtteranceScore(ErrorCounts(), ErrorCounts())
    return UtteranceScore(
        _counts(jiwer.process_words(reference, hypothesis)),
        _counts(jiwer.process_characters(reference, hypothesis)),
    )


@dataclass(frozen=True)
class CorpusScore:
    words: ErrorCounts
    chars: ErrorCounts
    num_utterances: int

    @property
    def wer(self) -> float:
        return self.words.rate

    @property
    def cer(self) -> float:
        return self.chars.rate

    def as_dict(self) -> dict:
        return {
            "num_scored_utterances": self.num_utterances,
            "corpus_wer": self.wer,
            "corpus_cer": self.cer,
            "substitutions": self.words.substitutions,
            "deletions": self.words.deletions,
            "insertions": self.words.insertions,
            "hits": self.words.hits,
            "reference_word_count": self.words.ref_length,
            "char_substitutions": self.chars.substitutions,
            "char_deletions": self.chars.deletions,
            "char_insertions": self.chars.insertions,
            "reference_char_count": self.chars.ref_length,
        }


def corpus_score(scores: Iterable[UtteranceScore]) -> CorpusScore:
    words, chars, n = ErrorCounts(), ErrorCounts(), 0
    for s in scores:
        words, chars, n = words + s.words, chars + s.chars, n + 1
    return CorpusScore(words, chars, n)


def corpus_rate_from_arrays(errors: np.ndarray, ref_lengths: np.ndarray) -> float:
    total = ref_lengths.sum()
    return float(errors.sum() / total) if total > 0 else float("nan")


def relative_reduction(baseline_wer: float, system_wer: float) -> float:
    """Relative WER reduction vs. baseline: positive = improvement, negative = degradation."""
    if not baseline_wer or np.isnan(baseline_wer):
        return float("nan")
    return (baseline_wer - system_wer) / baseline_wer


def bootstrap_ci(
    errors: Sequence[int],
    ref_lengths: Sequence[int],
    n_samples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI of a corpus-level rate (utterances resampled)."""
    e, n = np.asarray(errors, float), np.asarray(ref_lengths, float)
    if len(e) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(e), size=(n_samples, len(e)))
    rates = e[idx].sum(1) / np.maximum(n[idx].sum(1), 1e-12)
    a = (1 - confidence) / 2
    return float(np.quantile(rates, a)), float(np.quantile(rates, 1 - a))


@dataclass(frozen=True)
class PairedComparison:
    baseline_wer: float
    system_wer: float
    delta_wer: float            # system - baseline (negative = system better)
    delta_ci: tuple[float, float]
    relative_reduction: float
    relative_reduction_ci: tuple[float, float]
    p_system_not_better: float  # fraction of bootstrap samples with delta >= 0
    p_two_sided: float = float("nan")  # 2 * min(P(delta >= 0), P(delta <= 0)), capped at 1

    def as_dict(self, prefix: str = "") -> dict:
        return {
            f"{prefix}baseline_wer": self.baseline_wer,
            f"{prefix}system_wer": self.system_wer,
            f"{prefix}delta_wer": self.delta_wer,
            f"{prefix}delta_wer_ci_low": self.delta_ci[0],
            f"{prefix}delta_wer_ci_high": self.delta_ci[1],
            f"{prefix}relative_wer_reduction": self.relative_reduction,
            f"{prefix}relative_wer_reduction_ci_low": self.relative_reduction_ci[0],
            f"{prefix}relative_wer_reduction_ci_high": self.relative_reduction_ci[1],
            f"{prefix}p_system_not_better": self.p_system_not_better,
            f"{prefix}p_two_sided": self.p_two_sided,
            f"{prefix}significant": bool(self.delta_ci[0] > 0 or self.delta_ci[1] < 0),
        }


def paired_bootstrap(
    base_errors: Sequence[int],
    sys_errors: Sequence[int],
    ref_lengths: Sequence[int],
    n_samples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> PairedComparison:
    """Paired bootstrap of WER difference on the *same* utterances (same references)."""
    b, s, n = (np.asarray(x, float) for x in (base_errors, sys_errors, ref_lengths))
    if not (len(b) == len(s) == len(n)):
        raise ValueError("Paired bootstrap needs aligned per-utterance arrays")
    base_wer, sys_wer = corpus_rate_from_arrays(b, n), corpus_rate_from_arrays(s, n)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), size=(n_samples, len(n)))
    denom = np.maximum(n[idx].sum(1), 1e-12)
    bw, sw = b[idx].sum(1) / denom, s[idx].sum(1) / denom
    delta = sw - bw
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(bw > 0, (bw - sw) / bw, np.nan)
    a = (1 - confidence) / 2
    q = lambda x: (float(np.nanquantile(x, a)), float(np.nanquantile(x, 1 - a)))  # noqa: E731
    return PairedComparison(
        baseline_wer=base_wer,
        system_wer=sys_wer,
        delta_wer=sys_wer - base_wer,
        delta_ci=q(delta),
        relative_reduction=relative_reduction(base_wer, sys_wer),
        relative_reduction_ci=q(rel) if np.any(~np.isnan(rel)) else (float("nan"), float("nan")),
        p_system_not_better=float(np.mean(delta >= 0)),
        p_two_sided=float(min(1.0, 2 * min(np.mean(delta >= 0), np.mean(delta <= 0)))),
    )


def holm_adjust(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (family-wise error control), same order as the input."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()
