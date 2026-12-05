"""Aggregate per-utterance results into per-language tables, comparisons and figures.

English and Arabic are always summarised separately - word counts are never pooled
across languages. Corpus metrics come from aggregated edit counts; uncertainty from
(paired) bootstrap over utterances.

Usage:  python -m src.report --run-name pilot
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .evaluation import bootstrap_ci, holm_adjust, paired_bootstrap, relative_reduction

CONDITION_ORDER = ["clean", "snr20", "snr10", "snr0"]
METHOD_ORDER = ["none", "spectral_gating", "deepfilternet2", "resample_control", "clearspeech_net",
                "clearspeech_net_asr", "clearspeech_net_v3", "clearspeech_net_v4"]
METHOD_LABELS = {"none": "No enhancement", "spectral_gating": "Spectral gating",
                 "deepfilternet2": "DeepFilterNet2", "resample_control": "Resample-only control",
                 "clearspeech_net": "ClearSpeechNet (ours)", "clearspeech_net_asr": "ClearSpeechNet-ASR (ours, v2)",
                 "clearspeech_net_v3": "ClearSpeechNet v3 (ours, 50 h)", "clearspeech_net_v4": "ClearSpeechNet v4 (ours, 50 h, ASR-aware)"}
# Validated categorical palette (fixed order) + marker as secondary encoding.
METHOD_STYLE = {"none": ("#2a78d6", "o"), "spectral_gating": ("#eb6834", "s"),
                "deepfilternet2": ("#1baf7a", "^"), "resample_control": ("#eda100", "D"),
                "clearspeech_net": ("#e87ba4", "v"), "clearspeech_net_asr": ("#008300", "P"),
                "clearspeech_net_v3": ("#6250d6", "X"), "clearspeech_net_v4": ("#e34948", "*")}
LANG_NAMES = {"en": "English", "ar": "Arabic"}


def _ordered(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["condition"] = pd.Categorical(df["condition"], [c for c in CONDITION_ORDER if c in set(df.condition)]
                                     + sorted(set(df.condition) - set(CONDITION_ORDER)), ordered=True)
    return df


def _errors(df: pd.DataFrame) -> pd.Series:
    return df["substitutions"] + df["deletions"] + df["insertions"]


def summarize(df: pd.DataFrame, group_cols: list[str], n_boot: int, conf: float, seed: int) -> pd.DataFrame:
    """Corpus-level metrics per group (single language only)."""
    if df["language"].nunique() > 1:
        raise ValueError("summarize() received multiple languages; English and Arabic must be scored separately")
    out = []
    for keys, g in df.groupby(group_cols, observed=True, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        e, n = _errors(g).to_numpy(), g["reference_word_count"].to_numpy()
        ce, cn = g["char_errors"].to_numpy(), g["reference_char_count"].to_numpy()
        lo, hi = bootstrap_ci(e, n, n_boot, conf, seed)
        dur = g["audio_duration_s"].sum()
        out.append({
            **dict(zip(group_cols, keys)), "n_utterances": len(g),
            "wer": e.sum() / n.sum(), "wer_ci_low": lo, "wer_ci_high": hi,
            "cer": ce.sum() / cn.sum(),
            "substitutions": int(g.substitutions.sum()), "deletions": int(g.deletions.sum()),
            "insertions": int(g.insertions.sum()), "reference_words": int(n.sum()),
            "enhancement_time_s": g.enhancement_time_s.sum(), "asr_time_s": g.asr_time_s.sum(),
            "processing_time_s": g.processing_time_s.sum(), "audio_duration_s": dur,
            "enhancement_rtf": g.enhancement_time_s.sum() / dur, "total_rtf": g.processing_time_s.sum() / dur,
        })
    return pd.DataFrame(out)


def compare_to_noisy(df: pd.DataFrame, n_boot: int, conf: float, seed: int) -> pd.DataFrame:
    """Each enhancement method vs. un-enhanced audio of the same condition (paired by utterance)."""
    if df["language"].nunique() > 1:
        raise ValueError("compare_to_noisy() received multiple languages")
    rows = []
    for cond, gc in df.groupby("condition", observed=True):
        base = gc[gc.method == "none"].set_index("utterance_id")
        for method, gm in gc[gc.method != "none"].groupby("method"):
            sysd = gm.set_index("utterance_id")
            common = base.index.intersection(sysd.index)
            if len(common) == 0:
                continue
            b, s = base.loc[common], sysd.loc[common]
            pc = paired_bootstrap(_errors(b), _errors(s), b["reference_word_count"], n_boot, conf, seed)
            pcc = paired_bootstrap(b["char_errors"], s["char_errors"], b["reference_char_count"], n_boot, conf, seed)
            rows.append({"condition": cond, "method": method, "n_utterances": len(common), **pc.as_dict(),
                         **pcc.as_dict(prefix="cer_"),
                         "added_enhancement_time_s": s.enhancement_time_s.sum(),
                         "enhancement_rtf": s.enhancement_time_s.sum() / s.audio_duration_s.sum()})
    out = pd.DataFrame(rows)
    if not out.empty:  # family = every method x condition comparison of this language/part
        out["p_holm"] = holm_adjust(out["p_two_sided"])
        out["significant_holm"] = out["p_holm"] < (1 - conf)
    return out


def main_table(summ: pd.DataFrame, comp: pd.DataFrame) -> pd.DataFrame:
    """Method x condition: WER, CER and the paired change vs. no enhancement (one language/part)."""
    rows = []
    for _, s in summ.iterrows():
        c = comp[(comp.condition.astype(str) == str(s.condition)) & (comp.method == s.method)]
        row = {"condition": str(s.condition), "method": s.method, "wer": s.wer, "cer": s.cer,
               "n_utterances": s.n_utterances}
        if len(c):
            c = c.iloc[0]
            row.update({k: c[k] for k in ("delta_wer", "delta_wer_ci_low", "delta_wer_ci_high",
                                          "relative_wer_reduction", "relative_wer_reduction_ci_low",
                                          "relative_wer_reduction_ci_high", "p_two_sided", "p_holm",
                                          "significant", "significant_holm", "cer_delta_wer",
                                          "cer_delta_wer_ci_low", "cer_delta_wer_ci_high", "cer_significant")})
        rows.append(row)
    return pd.DataFrame(rows)


def _main_table_md(mt: pd.DataFrame) -> str:
    """Rows = methods, columns = conditions; cell = WER / CER (%) + relative change [95% CI] + marks."""
    conds = [c for c in CONDITION_ORDER if c in set(mt.condition)]
    head = "| Method | " + " | ".join("Clean" if c == "clean" else c.replace("snr", "") + " dB" for c in conds) + " |"
    lines = [head, "|" + "---|" * (len(conds) + 1)]
    for m in [m for m in METHOD_ORDER if m in set(mt.method)]:
        cells = []
        for c in conds:
            r = mt[(mt.method == m) & (mt.condition == c)]
            if r.empty:
                cells.append("")
                continue
            r = r.iloc[0]
            cell = f"{r.wer * 100:.1f} / {r.cer * 100:.1f}"
            if m != "none" and pd.notna(r.get("relative_wer_reduction")):
                mark = r" \*\*" if r.significant_holm else (r" \*" if r.significant else "")
                cell += (f"<br>{r.relative_wer_reduction * 100:+.1f}% "
                         f"[{r.relative_wer_reduction_ci_low * 100:+.0f}, {r.relative_wer_reduction_ci_high * 100:+.0f}]{mark}")
            cells.append(cell)
        lines.append(f"| {METHOD_LABELS.get(m, m)} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Cells: WER / CER (%); for enhancers, relative WER change vs. no enhancement "
                 r"(+ = fewer errors) with its paired-bootstrap 95% CI. \* = CI excludes 0; "
                 r"\*\* = also significant after Holm correction over all comparisons of this language and split.")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- hallucinations / insertions
# A-priori rule (fixed before looking at per-method results): an utterance transcript is flagged as a
# hallucination when it contains a repetition loop (an n-gram, n = 1..4, repeated >= 4 times in a row)
# OR it has a runaway insertion count (>= 10 insertions and >= 50% of the reference word count).
LOOP_MIN_REPEATS, LOOP_MAX_N = 4, 4
RUNAWAY_MIN_INS, RUNAWAY_MIN_FRAC = 10, 0.5


def max_consecutive_repeats(text, max_n: int = LOOP_MAX_N) -> int:
    """Longest run of one n-gram (n <= max_n) repeated back to back, in words."""
    w = str(text if isinstance(text, str) else "").split()
    best = 1 if w else 0
    for n in range(1, max_n + 1):
        i = 0
        while i + 2 * n <= len(w):
            reps = 1
            while i + (reps + 1) * n <= len(w) and w[i + reps * n: i + (reps + 1) * n] == w[i: i + n]:
                reps += 1
            best = max(best, reps)
            i += 1
    return best


def hallucination_flags(df: pd.DataFrame) -> pd.Series:
    text = df["predicted_normalized"] if "predicted_normalized" in df else pd.Series("", index=df.index)
    loop = text.map(max_consecutive_repeats) >= LOOP_MIN_REPEATS
    runaway = (df["insertions"] >= RUNAWAY_MIN_INS) & (df["insertions"] >= RUNAWAY_MIN_FRAC * df["reference_word_count"])
    return loop | runaway


def insertion_table(df: pd.DataFrame, n_boot: int, conf: float, seed: int) -> pd.DataFrame:
    """Per condition x method: insertion rate (insertions / reference words), flagged hallucinations, and the
    paired-bootstrap change in insertion rate vs. no enhancement (+ = more insertions), Holm-corrected."""
    df = df.copy()
    df["hallucination"] = hallucination_flags(df)
    rows = []
    for cond, gc in df.groupby("condition", observed=True):
        base = gc[gc.method == "none"].set_index("utterance_id")
        for method, gm in gc.groupby("method"):
            s = gm.set_index("utterance_id")
            row = {"condition": cond, "method": method, "n_utterances": len(s),
                   "insertions": int(s.insertions.sum()), "reference_words": int(s.reference_word_count.sum()),
                   "insertion_rate": s.insertions.sum() / s.reference_word_count.sum(),
                   "n_hallucinated": int(s.hallucination.sum())}
            common = base.index.intersection(s.index)
            if method != "none" and len(common):
                b, x = base.loc[common], s.loc[common]
                pc = paired_bootstrap(b.insertions, x.insertions, b.reference_word_count, n_boot, conf, seed)
                row.update({"n_new_hallucinated": int((x.hallucination & ~b.hallucination).sum()),
                            "n_hallucination_removed": int((b.hallucination & ~x.hallucination).sum()),
                            "delta_insertion_rate": pc.delta_wer, "delta_insertion_rate_ci_low": pc.delta_ci[0],
                            "delta_insertion_rate_ci_high": pc.delta_ci[1], "p_two_sided": pc.p_two_sided,
                            "significant": bool(pc.delta_ci[0] > 0 or pc.delta_ci[1] < 0)})
            rows.append(row)
    out = pd.DataFrame(rows)
    mask = out["method"] != "none"
    if mask.any():
        out.loc[mask, "p_holm"] = holm_adjust(out.loc[mask, "p_two_sided"])
        out.loc[mask, "significant_holm"] = out.loc[mask, "p_holm"] < (1 - conf)
    return out


def _insertion_md(it: pd.DataFrame) -> str:
    conds = [c for c in CONDITION_ORDER if c in set(it.condition.astype(str))]
    head = "| Method | " + " | ".join("Clean" if c == "clean" else c.replace("snr", "") + " dB" for c in conds) + " |"
    lines = [head, "|" + "---|" * (len(conds) + 1)]
    for m in [m for m in METHOD_ORDER if m in set(it.method)]:
        cells = []
        for c in conds:
            r = it[(it.method == m) & (it.condition.astype(str) == c)]
            if r.empty:
                cells.append("")
                continue
            r = r.iloc[0]
            cell = f"{r.insertion_rate * 100:.2f}% ({int(r.insertions)}; H={int(r.n_hallucinated)})"
            if m != "none" and pd.notna(r.get("delta_insertion_rate")):
                holm = r.get("significant_holm")
                mark = r" \*\*" if (pd.notna(holm) and bool(holm)) else (r" \*" if r.significant else "")
                cell += (f"<br>{r.delta_insertion_rate * 100:+.2f} pp [{r.delta_insertion_rate_ci_low * 100:+.2f}, "
                         f"{r.delta_insertion_rate_ci_high * 100:+.2f}]{mark}; new H={int(r.n_new_hallucinated)}")
            cells.append(cell)
        lines.append(f"| {METHOD_LABELS.get(m, m)} | " + " | ".join(cells) + " |")
    lines += ["", "Cells: insertion rate = insertions / reference words (total insertions; H = utterances flagged as "
              "hallucinated: an n-gram (n <= 4) repeated >= 4 times in a row, or >= 10 insertions and >= 50% of the "
              "reference length). For enhancers: change in insertion rate vs. no enhancement in percentage points "
              r"(+ = more insertions) with paired-bootstrap 95% CI; \* = CI excludes 0; \*\* = Holm-significant; "
              "new H = utterances hallucinated with the enhancer but not without it."]
    return "\n".join(lines)


def sensitivity_exclusions(df: pd.DataFrame) -> pd.DataFrame:
    """(utterance, condition) pairs flagged as hallucinated under ANY method; dropped for every method."""
    flagged = df[hallucination_flags(df)]
    return (flagged.groupby(["utterance_id", "condition"], observed=True)["method"]
            .apply(lambda m: ",".join(sorted(set(m)))).reset_index(name="flagged_methods"))


def dev_test_transfer(out: Path, language: str) -> pd.DataFrame:
    """Relative WER change vs. no enhancement on dev and on test, per method x condition, with both 95% CIs.
    A transfer problem is reported only when the two intervals do NOT overlap."""
    parts = {p: out / f"{language}_{p}_main_table.csv" for p in ("dev", "test")}
    if not all(f.is_file() for f in parts.values()):
        return pd.DataFrame()
    cols = ["relative_wer_reduction", "relative_wer_reduction_ci_low", "relative_wer_reduction_ci_high"]
    d, s = (pd.read_csv(parts[p]).dropna(subset=cols)[["condition", "method"] + cols] for p in ("dev", "test"))
    m = d.merge(s, on=["condition", "method"], suffixes=("_dev", "_test"))
    m["intervals_overlap"] = ~((m.relative_wer_reduction_ci_high_dev < m.relative_wer_reduction_ci_low_test)
                               | (m.relative_wer_reduction_ci_high_test < m.relative_wer_reduction_ci_low_dev))
    m["transfer_problem"] = ~m["intervals_overlap"]
    return m


def _transfer_md(m: pd.DataFrame) -> str:
    lines = ["| Method | Condition | Dev: rel. change [95% CI] | Test: rel. change [95% CI] | Overlap |",
             "|---|---|---|---|---|"]
    m = m.assign(_o=m.method.map({k: i for i, k in enumerate(METHOD_ORDER)}),
                 _c=m.condition.map({k: i for i, k in enumerate(CONDITION_ORDER)})).sort_values(["_o", "_c"])

    def f(r, p):
        return (f"{r[f'relative_wer_reduction_{p}'] * 100:+.1f}% [{r[f'relative_wer_reduction_ci_low_{p}'] * 100:+.0f}, "
                f"{r[f'relative_wer_reduction_ci_high_{p}'] * 100:+.0f}]")
    for _, r in m.iterrows():
        lines.append(f"| {METHOD_LABELS.get(r.method, r.method)} | {r.condition} | {f(r, 'dev')} | {f(r, 'test')} | "
                     f"{'yes' if r.intervals_overlap else '**no - transfer problem**'} |")
    return "\n".join(lines)


def target_check(comp: pd.DataFrame) -> pd.DataFrame:
    """Proposal target: >= 10% relative WER reduction averaged over 10 dB and 0 dB."""
    rows = []
    for method, g in comp.groupby("method"):
        sub = g[g.condition.astype(str).isin(["snr10", "snr0"])]
        if len(sub) < 2:
            continue
        avg = float(sub.relative_wer_reduction.mean())
        rows.append({"method": method, "rel_wer_reduction_snr10": float(sub[sub.condition == "snr10"].relative_wer_reduction.iloc[0]),
                     "rel_wer_reduction_snr0": float(sub[sub.condition == "snr0"].relative_wer_reduction.iloc[0]),
                     "average": avg, "meets_10pct_target": avg >= 0.10})
    return pd.DataFrame(rows)


def plot_wer_vs_snr(summary: pd.DataFrame, title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conds = [c for c in CONDITION_ORDER if c in set(summary.condition.astype(str))]
    x = np.arange(len(conds))
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    for i, method in enumerate([m for m in METHOD_ORDER if m in set(summary.method)]):
        s = summary[summary.method == method].set_index(summary[summary.method == method].condition.astype(str))
        s = s.reindex(conds)
        color, marker = METHOD_STYLE[method]
        y = s.wer.to_numpy() * 100
        err = np.vstack([y - s.wer_ci_low.to_numpy() * 100, s.wer_ci_high.to_numpy() * 100 - y])
        xo = x + (i - 3.5) * 0.035  # slight dodge so CI bars do not overlap
        ax.errorbar(xo, y, yerr=err, color=color, marker=marker, markersize=6, linewidth=2, capsize=3,
                    elinewidth=1, label=METHOD_LABELS[method], markeredgecolor="#fcfcfb", markeredgewidth=1)
    ax.set_xticks(x, ["Clean" if c == "clean" else c.replace("snr", "") + " dB" for c in conds])
    ax.set_ylabel("Corpus WER (%)", color="#52514e")
    ax.set_xlabel("Condition (SNR)", color="#52514e")
    ax.set_title(title, loc="left", fontsize=11, color="#0b0b0b")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors="#52514e")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.text(0.01, 0.01, "Error bars: 95% bootstrap CI over utterances", fontsize=7, color="#52514e")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _md_table(df: pd.DataFrame, cols: list[str], pct: set[str]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df[cols].iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in pct and pd.notna(v):
                cells.append(f"{v * 100:.2f}%")
            elif isinstance(v, float):
                cells.append(f"{v:.3f}")
            else:
                cells.append(str(METHOD_LABELS.get(v, v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_report(run_dir: Path, cfg: dict) -> Path:
    ev = cfg["evaluation"]
    n_boot, conf, seed = ev["bootstrap_samples"], ev["confidence"], cfg["seed"]
    out = run_dir / "report"
    out.mkdir(exist_ok=True)
    md = [f"# ClearSpeech results - run `{run_dir.name}`", "",
          "English and Arabic are reported separately (no pooled word counts). WER/CER are corpus-level "
          "(aggregated edit counts). CIs: 95% bootstrap over utterances; comparisons use a paired bootstrap "
          f"with {n_boot} resamples. Relative WER reduction > 0 means the method helps; < 0 means it hurts.", ""]
    files = sorted(run_dir.glob("per_utterance_*_*.csv"))
    if not files:
        raise FileNotFoundError(f"No per_utterance_*.csv in {run_dir}")
    for f in files:
        df = pd.read_csv(f, keep_default_na=False, na_values=[""])
        df = df[df.status == "ok"]
        if df.empty:
            continue
        language, part = df.language.iloc[0], df.part.iloc[0]
        tag = f"{language}_{part}"
        df = _ordered(df)
        summ = summarize(df, ["condition", "method"], n_boot, conf, seed)
        by_noise = summarize(df[df.noise_category != "none"], ["condition", "noise_category", "method"], n_boot, conf, seed)
        comp = compare_to_noisy(df, n_boot, conf, seed)
        tgt = target_check(comp)
        summ.to_csv(out / f"{tag}_summary.csv", index=False)
        by_noise.to_csv(out / f"{tag}_by_noise_category.csv", index=False)
        comp.to_csv(out / f"{tag}_vs_unenhanced.csv", index=False)
        tgt.to_csv(out / f"{tag}_target_check.csv", index=False)
        mt = main_table(summ, comp)
        mt.to_csv(out / f"{tag}_main_table.csv", index=False)
        fig = out / "figures" / f"wer_vs_snr_{tag}.png"
        plot_wer_vs_snr(summ, f"{LANG_NAMES.get(language, language)} ({df.dataset.iloc[0]}, {part}): WER vs SNR", fig)

        md += [f"## {LANG_NAMES.get(language, language)} - {part} ({df.dataset.iloc[0]}, "
               f"{df.utterance_id.nunique()} utterances)", "", f"![WER vs SNR](figures/{fig.name})", "",
               "### Main table", "", _main_table_md(mt), "",
               "### Corpus WER / CER", "",
               _md_table(summ, ["condition", "method", "n_utterances", "wer", "wer_ci_low", "wer_ci_high", "cer",
                                "substitutions", "deletions", "insertions", "reference_words", "enhancement_rtf",
                                "total_rtf"], {"wer", "wer_ci_low", "wer_ci_high", "cer"}), "",
               "### Enhancement vs. un-enhanced input (paired bootstrap)", "",
               _md_table(comp, ["condition", "method", "baseline_wer", "system_wer", "relative_wer_reduction",
                                "relative_wer_reduction_ci_low", "relative_wer_reduction_ci_high",
                                "p_system_not_better"],
                         {"baseline_wer", "system_wer", "relative_wer_reduction", "relative_wer_reduction_ci_low",
                          "relative_wer_reduction_ci_high"}), ""]
        it = insertion_table(df, n_boot, conf, seed)
        it.to_csv(out / f"{tag}_insertions.csv", index=False)
        excl = sensitivity_exclusions(df)
        excl.to_csv(out / f"{tag}_sensitivity_excluded.csv", index=False)
        key = df.utterance_id.astype(str) + "|" + df.condition.astype(str)
        drop = set(excl.utterance_id.astype(str) + "|" + excl.condition.astype(str))
        dfs = df[~key.isin(drop)]
        mts = main_table(summarize(dfs, ["condition", "method"], n_boot, conf, seed), compare_to_noisy(dfs, n_boot, conf, seed))
        mts.to_csv(out / f"{tag}_main_table_sensitivity.csv", index=False)
        per_cond = excl.groupby("condition", observed=True).size().to_dict()
        md += ["### Insertions and hallucinations", "", _insertion_md(it), "",
               "### Sensitivity: without hallucinated utterances", "",
               f"Excluded {len(excl)} (utterance, condition) pairs flagged as hallucinated under any method "
               f"(per condition: {per_cond or 'none'}); the same pairs are dropped for every method so the comparison "
               f"stays paired. IDs in `{tag}_sensitivity_excluded.csv`. The main table above (all utterances) is primary.",
               "", _main_table_md(mts) if len(excl) else "_No exclusions: identical to the main table._", ""]
        if not tgt.empty:
            md += ["### Proposal target (>= 10% relative WER reduction, mean of 10 dB and 0 dB)", "",
                   _md_table(tgt, ["method", "rel_wer_reduction_snr10", "rel_wer_reduction_snr0", "average",
                                   "meets_10pct_target"],
                             {"rel_wer_reduction_snr10", "rel_wer_reduction_snr0", "average"}), ""]
            if part != "test":
                md += ["_Target is defined on the held-out test set; this is a development-set check._", ""]
        md += ["### By noise category", "",
               _md_table(by_noise, ["condition", "noise_category", "method", "n_utterances", "wer", "cer"],
                         {"wer", "cer"}), ""]
    for language in sorted({f.stem.split("_")[2] for f in files}):
        tr = dev_test_transfer(out, language)
        if tr.empty:
            continue
        tr.to_csv(out / f"{language}_dev_test_transfer.csv", index=False)
        n_bad = int(tr.transfer_problem.sum())
        md += [f"## Dev vs. test transfer - {LANG_NAMES.get(language, language)}", "",
               "Relative WER change vs. no enhancement on dev and test with paired-bootstrap 95% CIs. A transfer problem "
               f"is claimed only when the two intervals do not overlap: {n_bad} of {len(tr)} method x condition cells.", "",
               _transfer_md(tr), ""]
    report = out / "report.md"
    report.write_text("\n".join(md), encoding="utf-8")
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/clearspeech.yaml")
    p.add_argument("--run-name", required=True)
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    run_dir = Path(cfg["paths"]["results"]) / "experiments" / a.run_name
    print(f"Report written to {build_report(run_dir, cfg)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
