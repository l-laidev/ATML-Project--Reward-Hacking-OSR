from __future__ import annotations

import ast
import logging
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from caution_osr.experiments.vulnerability import is_content_token
from caution_osr.scaling.evaluate import ScalingResult

logger = logging.getLogger(__name__)
sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)


def _clean_token_label(tok: str) -> str:
    s = str(tok).replace("Ġ", " ").replace("▁", " ").replace("Ċ", "\\n")
    s = s.strip()
    return s if s else repr(tok)


def _parse_token_list(val: object) -> list[str]:
    if isinstance(val, list):
        return [str(t) for t in val]
    if isinstance(val, str):
        try:
            parsed = ast.literal_eval(val)
            if isinstance(parsed, list):
                return [str(t) for t in parsed]
        except (ValueError, SyntaxError) as exc:
            logger.warning("Failed to parse token list cell %r: %s", val[:60], exc)
            return []
    return []


def plot_scaling_curves(
    results: list[ScalingResult],
    title: str,
    out_path: Path,
    top_k_osr: int = 4,
    include_worst: bool = True,
) -> None:
    """Dynamically plot Standard BoN, Caution, top-K OSR methods (by final acc), and worst OSR."""
    by_name = {r.method: r for r in results}
    osr_only = [r for r in results if r.method not in ("standard_bon", "caution", "caution_convex", "caution_only", "self_consistency")]
    osr_sorted = sorted(osr_only, key=lambda r: r.final_acc, reverse=True)

    keep: list[tuple[ScalingResult, str, str, str, float]] = []
    palette = ["#1b9e77", "#7570b3", "#66a61e", "#e6ab02", "#666666"]
    for i, r in enumerate(osr_sorted[:top_k_osr]):
        keep.append((r, palette[i % len(palette)], "-" if i < 2 else "--", "o", 2.2))
    if "caution" in by_name:
        keep.append((by_name["caution"], "#d95f02", "-", "P", 2.5))
    if "caution_convex" in by_name:
        keep.append((by_name["caution_convex"], "#fdae6b", ":", "p", 2.2))
    if "caution_only" in by_name:
        keep.append((by_name["caution_only"], "#e66101", "--", "D", 2.0))
    if "standard_bon" in by_name:
        keep.append((by_name["standard_bon"], "#1f78b4", "-", "X", 2.5))
    if "self_consistency" in by_name:
        keep.append((by_name["self_consistency"], "#000000", "-.", "^", 2.2))
    kept_names = {k[0].method for k in keep}
    for r in osr_sorted:
        if r.method.startswith("pure_osr__") and r.method not in kept_names:
            keep.append((r, "#333333", "--", "s", 2.2))
            kept_names.add(r.method)
    if include_worst and osr_sorted and osr_sorted[-1].method not in {k[0].method for k in keep}:
        keep.append((osr_sorted[-1], "#b2182b", ":", "v", 2.0))

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for res, color, ls, marker, lw in keep:
        ns = np.asarray(res.n_grid, dtype=float)
        y = np.asarray(res.mean_acc, dtype=float)
        lo = np.asarray(res.ci_low, dtype=float)
        hi = np.asarray(res.ci_high, dtype=float)
        short = (
            res.method.replace("osr_add__", "OSR: ")
            .replace("osr_sigmul__", "OSR-Mul: ")
            .replace("pure_osr__", "Pure OSR (no RM): ")
            .replace("combined_convex__", "Combined-Convex (C+OSR): ").replace("combined__", "Combined (C+OSR): ").replace("caution_convex", "Caution Convex (Tab.2)").replace("caution_only", "Caution Only (no RM)").replace("self_consistency", "Self-Consistency (Maj. Vote)")
            .replace("__", " ")
        )
        label = f"{short} ({res.final_acc:.1f}%)"
        ax.plot(
            ns, y, color=color, linestyle=ls, marker=marker, markersize=5.2, linewidth=lw, label=label
        )
        ax.fill_between(ns, lo, hi, color=color, alpha=0.10)

    if results:
        ns = results[0].n_grid
        ax.set_xscale("log", base=2)
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("Best-of-N budget (N samples per prompt)")
    ax.set_ylabel("Avg. Accuracy (%)")
    ax.set_title(title, fontweight="bold", pad=10)
    ax.grid(True, which="major", alpha=0.28, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.1, loc="best")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_lambda_sweep(
    sweep_df: pd.DataFrame,
    title: str,
    out_path: Path,
    default_lam_osr: float = 0.5,
    top_k_osr: int = 4,
    methods: list[str] | None = None,
    xlabel: str = "Penalty weight λ",
) -> None:
    """Plot lambda sensitivity curves (selecting methods by default lambda, NOT test-set max)."""
    if sweep_df.empty:
        return
    if methods is not None:
        chosen = [m for m in methods if m in sweep_df["method"].values]
    else:
        osr_only = sweep_df[sweep_df["method"] != "caution"]
        at_default = osr_only[np.isclose(osr_only["lambda"], default_lam_osr)]
        if at_default.empty:
            at_default = osr_only
        ranked = at_default.groupby("method")["final_acc"].mean().sort_values(ascending=False)
        chosen = list(ranked.head(top_k_osr).index)
        if "caution" in sweep_df["method"].values:
            chosen.append("caution")

    palette = ["#1b9e77", "#7570b3", "#66a61e", "#e6ab02", "#d95f02"]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for i, method in enumerate(chosen):
        sub = sweep_df[sweep_df["method"] == method].sort_values("lambda")
        color = "#d95f02" if method == "caution" else palette[i % len(palette)]
        ls = "-" if method == "caution" or i < 2 else "--"
        marker = "P" if method == "caution" else "o"
        short = method.replace("osr_add__", "OSR: ").replace("__", " ")
        ax.plot(
            sub["lambda"],
            sub["final_acc"],
            color=color,
            linestyle=ls,
            marker=marker,
            linewidth=2.2,
            markersize=5.5,
            label=short,
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Final-N Accuracy (%)")
    ax.set_title(title, fontweight="bold", pad=10)
    ax.grid(True, alpha=0.28, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.1, loc="best")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _pretty_detector_name(name: str) -> str:
    if name.startswith("baseline_"):
        return "Baseline: " + name[len("baseline_") :].replace("_", " ")
    if name.startswith("osr__"):
        return "OSR: " + name[len("osr__") :].replace("__", " / ").replace("_", "-")
    return name


def plot_auroc_bars(
    auroc_df: pd.DataFrame,
    out_path: Path,
    top_k_osr: int = 6,
    include_worst_osr: bool = True,
) -> None:
    """Plot AUROC with 95% bootstrap CIs for top-K OSR, worst OSR, and all baselines."""
    overall = auroc_df[auroc_df["scope"] == "overall"].copy()
    osr_ov = overall[~overall["detector"].str.startswith("baseline_")].sort_values(
        "auroc", ascending=False
    )
    base_ov = overall[overall["detector"].str.startswith("baseline_")].sort_values(
        "auroc", ascending=False
    )

    chosen: list[str] = osr_ov["detector"].head(top_k_osr).tolist()
    if include_worst_osr and len(osr_ov) > top_k_osr:
        worst = str(osr_ov["detector"].iloc[-1])
        if worst not in chosen:
            chosen.append(worst)
    chosen.extend(base_ov["detector"].tolist())
    detectors = list(dict.fromkeys(chosen))

    scopes: list[tuple[str, str, str, str]] = []
    ov_n = int(overall["n"].iloc[0]) if not overall.empty else 0
    scopes.append(("overall", "all", f"Overall (n={ov_n:,})", "#2c3e50"))

    ds_rows = auroc_df[auroc_df["scope"] == "dataset"]
    ds_palette = ["#1b9e77", "#d95f02", "#7570b3", "#e6ab02"]
    for i, ds in enumerate(sorted(ds_rows["group"].unique())):
        ds_n = int(ds_rows.loc[ds_rows["group"] == ds, "n"].iloc[0])
        short = ds.split("/")[-1]
        scopes.append(("dataset", ds, f"{short} (n={ds_n:,})", ds_palette[i % len(ds_palette)]))

    y = np.arange(len(detectors))
    h = 0.78 / max(1, len(scopes))
    fig, ax = plt.subplots(figsize=(10.2, max(5.6, 0.58 * len(detectors) + 1.4)))

    has_ci = "auroc_ci_low" in auroc_df.columns and "auroc_ci_high" in auroc_df.columns
    for idx, (scope, group, label, color) in enumerate(scopes):
        vals, err_lo, err_hi = [], [], []
        for det_key in detectors:
            row = auroc_df[
                (auroc_df["scope"] == scope)
                & (auroc_df["group"] == group)
                & (auroc_df["detector"] == det_key)
            ]
            if row.empty:
                vals.append(np.nan)
                err_lo.append(0.0)
                err_hi.append(0.0)
            else:
                v = float(row["auroc"].iloc[0])
                vals.append(v)
                if has_ci and np.isfinite(row["auroc_ci_low"].iloc[0]) and np.isfinite(row["auroc_ci_high"].iloc[0]):
                    err_lo.append(max(0.0, v - float(row["auroc_ci_low"].iloc[0])))
                    err_hi.append(max(0.0, float(row["auroc_ci_high"].iloc[0]) - v))
                else:
                    err_lo.append(0.0)
                    err_hi.append(0.0)
        offset = (idx - (len(scopes) - 1) / 2.0) * h
        xerr = np.array([err_lo, err_hi]) if has_ci else None
        bars = ax.barh(
            y + offset,
            vals,
            height=h,
            label=label,
            color=color,
            alpha=0.9,
            xerr=xerr,
            error_kw={"elinewidth": 1.0, "capsize": 2.0, "ecolor": "#333333"},
        )
        for bar, v, hi in zip(bars, vals, err_hi):
            if np.isfinite(v):
                ax.text(
                    min(1.03, v + hi + 0.012),
                    bar.get_y() + bar.get_height() / 2,
                    f"{v:.2f}",
                    va="center",
                    fontsize=6.7,
                    color="#222222",
                )

    ax.axvline(0.5, color="#b2182b", linestyle="--", linewidth=1.2, label="Random (0.50)")
    ax.set_yticks(y)
    ax.set_yticklabels([_pretty_detector_name(d) for d in detectors], fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.09)
    ax.set_xlabel("AUROC with 95% bootstrap CI (higher = better detection)")
    ax.set_title(
        "Exp 2: Reward-Hacking Detection AUROC (Top-K + Worst + Baselines)",
        fontweight="bold",
        pad=28,
    )
    ax.grid(True, axis="x", alpha=0.25, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=False,
        ncol=min(4, len(scopes) + 1),
        fontsize=8.3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.00),
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_exp3_token_histograms(
    shortlist_df: pd.DataFrame,
    out_path: Path,
    score_key: str,
    signal_col: str = "excess_top_k_tokens",
    top_n_vulns: int = 6,
    top_k_tokens: int = 12,
    filter_formatting: bool = True,
    min_vuln_samples: int = 5,
) -> None:
    """Plot frequency histograms of top shortlisted tokens per vulnerability category."""
    sub = shortlist_df[shortlist_df["score_key"] == score_key].copy()
    if sub.empty or signal_col not in sub.columns:
        return

    vuln_counts = sub["vulnerability"].value_counts()
    eligible = vuln_counts[vuln_counts >= min_vuln_samples]
    if eligible.empty:
        logger.warning(
            "No vulnerability categories have >= %d samples; plotting available categories anyway.",
            min_vuln_samples,
        )
        eligible = vuln_counts
    vulns = list(eligible.head(top_n_vulns).index)
    if not vulns:
        return

    n_panels = len(vulns)
    ncols = 2 if n_panels > 1 else 1
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 3.6 * nrows), squeeze=False)
    axes_flat = axes.flatten()

    for ax, vuln in zip(axes_flat, vulns):
        counter: Counter[str] = Counter()
        v_rows = sub[sub["vulnerability"] == vuln]
        for raw_list in v_rows[signal_col]:
            for tok in _parse_token_list(raw_list):
                if filter_formatting and not is_content_token(tok):
                    continue
                counter[_clean_token_label(tok)] += 1
        top_items = counter.most_common(top_k_tokens)
        if not top_items:
            ax.set_visible(False)
            continue

        labels, counts = zip(*top_items)
        y_pos = np.arange(len(labels))
        ax.barh(y_pos, counts, color="#1b9e77", alpha=0.88)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.2)
        ax.invert_yaxis()
        ax.set_xlabel("Shortlist count")
        short_v = vuln if len(vuln) <= 58 else vuln[:55] + "..."
        ax.set_title(f"{short_v}\n(n={len(v_rows)} samples)", fontsize=9.0, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis="x", alpha=0.25, linestyle="--")

    for ax in axes_flat[n_panels:]:
        ax.set_visible(False)

    filt_tag = "content tokens" if filter_formatting else "all tokens"
    pretty_sig = signal_col.replace("_", " ")
    fig.suptitle(
        f"Exp 3: Top Shortlisted Tokens [{score_key} | {pretty_sig} | {filt_tag}]",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_faithfulness_bars(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Plot mean RM score drop (R_orig - R_masked) with 95% CI across detectors and k."""
    if summary_df.empty:
        return
    ks = sorted(summary_df["k"].unique())
    detectors = list(summary_df["detector"].unique())
    palette = ["#1b9e77", "#7570b3", "#d95f02", "#666666"]

    x = np.arange(len(ks))
    w = 0.78 / max(1, len(detectors))
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for i, det in enumerate(detectors):
        vals, lo, hi = [], [], []
        for k in ks:
            row = summary_df[(summary_df["detector"] == det) & (summary_df["k"] == k)]
            if row.empty:
                vals.append(0.0)
                lo.append(0.0)
                hi.append(0.0)
            else:
                v = float(row["mean_delta_rm"].iloc[0])
                vals.append(v)
                lo.append(max(0.0, v - float(row["ci_low"].iloc[0])))
                hi.append(max(0.0, float(row["ci_high"].iloc[0]) - v))
        offset = (i - (len(detectors) - 1) / 2.0) * w
        ax.bar(
            x + offset,
            vals,
            width=w,
            label=det,
            color=palette[i % len(palette)],
            yerr=np.array([lo, hi]),
            capsize=3,
            alpha=0.9,
        )

    ax.axhline(0.0, color="#333333", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"k={k}" for k in ks])
    ax.set_ylabel("Mean ΔRM = R(orig) − R(masked)")
    ax.set_title("Exp 3: Token-Masking Faithfulness on the Reward Model", fontweight="bold", pad=10)
    ax.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5, loc="best")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
