from __future__ import annotations

import ast
import logging
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from caution_osr.experiments.vulnerability import is_content_token
from caution_osr.scaling.evaluate import ScalingResult

logger = logging.getLogger(__name__)

# NeurIPS 2026 publication styling
sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.6,
    "axes.linewidth": 0.75,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
})

_LAYER_SHORT = {
    "last_layer": "LL",
    "discounted_sum": "DS",
    "discounted_diff": "DD",
    "max_diff": "MD",
}

_METRIC_SHORT = {
    "mls": "MLS",
    "msp": "MSP",
    "energy": "Energy",
    "entropy": "Entropy",
}

_FIXED_METHOD_STYLES: dict[str, tuple[str, str, str, float]] = {
    "standard_bon": ("#1f78b4", "-", "X", 2.0),
    "self_consistency": ("#000000", "-.", "^", 1.8),
    "caution": ("#d95f02", "-", "P", 2.0),
    "caution_only": ("#e6ab02", "--", "D", 1.6),
    "mls": ("#1b9e77", "-", "o", 1.8),
    "msp": ("#7570b3", "-", "s", 1.8),
    "energy": ("#e7298a", "-", "d", 1.8),
    "entropy": ("#66a61e", "-", "v", 1.8),
    "pure_osr": ("#4d4d4d", "--", "s", 1.6),
    "combined": ("#a65628", "-", "*", 2.2),
}

_METRIC_ORDER = ["mls", "msp", "energy", "entropy"]


def _short_agg(key: str) -> str:
    parts = key.split("__")
    m = _METRIC_SHORT.get(parts[0], parts[0])
    if len(parts) == 1:
        return m
    l_s = _LAYER_SHORT.get(parts[1], parts[1])
    if len(parts) == 2:
        return f"{m} ({l_s})"
    t_s = parts[2]
    return f"{m} ({l_s}, {t_s})"


def _short_ds_title(ds_key: str) -> str:
    return {
        "gsm8k_test": "GSM8K (flex)",
        "gsm8k_test_all_aggs": "GSM8K (all aggs)",
        "gsm8k_test__strict": "GSM8K (strict)",
        "math500_test": "MATH-500",
        "bbh_test": "BBH",
    }.get(ds_key, ds_key)


def _pow2_label(n: float) -> str:
    if n > 0:
        exp = np.log2(n)
        if np.isclose(exp, round(exp)):
            return rf"$2^{{{int(round(exp))}}}$"
    return str(int(n)) if float(n).is_integer() else f"{n:g}"



def _slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return s[:60] if s else "category"


def _clean_token_label(tok: str) -> str:
    s = str(tok).replace("Ġ", " ").replace("▁", " ").replace("Ċ", "\n").strip()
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


def _method_metric(method: str) -> str | None:
    if method.startswith("osr_add__"):
        return method[len("osr_add__") :].split("__", 1)[0]
    return None


def _method_style(method: str) -> tuple[str, str, str, float]:
    if method in _FIXED_METHOD_STYLES:
        return _FIXED_METHOD_STYLES[method]
    if method.startswith("pure_osr__"):
        return _FIXED_METHOD_STYLES["pure_osr"]
    if method.startswith("combined__"):
        return _FIXED_METHOD_STYLES["combined"]
    metric = _method_metric(method)
    if metric in _FIXED_METHOD_STYLES:
        return _FIXED_METHOD_STYLES[metric]
    return ("#7f7f7f", ":", "o", 1.5)


def _method_label(method: str, lam_note: str | None = None) -> str:
    if method == "standard_bon":
        base = "BoN"
    elif method == "self_consistency":
        base = "SC"
    elif method == "caution":
        base = "Caution"
    elif method == "caution_only":
        base = "Caution only"
    elif method.startswith("osr_add__"):
        base = _short_agg(method[len("osr_add__") :])
    elif method.startswith("pure_osr__"):
        base = "Pure " + _short_agg(method[len("pure_osr__") :])
    elif method.startswith("combined__"):
        base = "BoN+C+" + _short_agg(method[len("combined__") :])
    else:
        base = method.replace("__", " ")
    if lam_note:
        return f"{base} [{lam_note}]"
    return base


def _method_sort_key(method: str) -> tuple[int, str]:
    if method == "standard_bon":
        return (0, method)
    if method == "self_consistency":
        return (1, method)
    if method == "caution":
        return (2, method)
    if method.startswith("combined__"):
        return (3, method)
    metric = _method_metric(method)
    if metric is not None:
        idx = _METRIC_ORDER.index(metric) if metric in _METRIC_ORDER else len(_METRIC_ORDER)
        return (4 + idx, method)
    if method == "caution_only":
        return (20, method)
    if method.startswith("pure_osr__"):
        return (21, method)
    return (30, method)


def _select_ordered_curves(results: list[ScalingResult], top_k_osr: int = 4) -> list[ScalingResult]:
    by_name = {r.method: r for r in results}
    osr_add_all = [r for r in results if r.method.startswith("osr_add__")]
    keep_map: dict[str, ScalingResult] = {}
    for base in ("standard_bon", "self_consistency", "caution", "caution_only"):
        if base in by_name:
            keep_map[base] = by_name[base]
    for r in results:
        if r.method.startswith("pure_osr__") or r.method.startswith("combined__"):
            keep_map[r.method] = r
    distinct_metrics = {_method_metric(r.method) for r in osr_add_all}
    if len(osr_add_all) == len(distinct_metrics):
        for r in osr_add_all:
            keep_map[r.method] = r
    else:
        for r in sorted(osr_add_all, key=lambda r: r.final_acc, reverse=True)[:top_k_osr]:
            keep_map[r.method] = r
    return sorted(keep_map.values(), key=lambda r: _method_sort_key(r.method))


def plot_scaling_curves(
    results: list[ScalingResult],
    title: str,
    out_path: Path,
    top_k_osr: int = 4,
    include_worst: bool = False,
    method_lambdas: dict[str, str] | None = None,
) -> None:
    """Plot single-dataset BoN scaling curves (NeurIPS style, legend below x-axis)."""
    ordered = _select_ordered_curves(results, top_k_osr=top_k_osr)
    lam_map = method_lambdas or {}

    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    for res in ordered:
        color, ls, marker, lw = _method_style(res.method)
        ns = np.asarray(res.n_grid, dtype=float)
        y = np.asarray(res.mean_acc, dtype=float)
        lo = np.asarray(res.ci_low, dtype=float)
        hi = np.asarray(res.ci_high, dtype=float)
        lbl = _method_label(res.method, lam_map.get(res.method))
        ax.plot(ns, y, color=color, linestyle=ls, marker=marker, markersize=4.2, linewidth=lw, label=lbl)
        ax.fill_between(ns, lo, hi, color=color, alpha=0.09)

    if results:
        ns = results[0].n_grid
        ax.set_xscale("log", base=2)
        ax.set_xticks(ns)
        ax.set_xticklabels([_pow2_label(n) for n in ns])
    ax.set_xlabel(r"Best-of-$N$ budget ($N$)")
    ax.set_ylabel(r"Accuracy (%)")
    ax.set_title(title, pad=6)
    ax.grid(True, which="major")
    ncol = min(4, max(2, int(np.ceil(len(ordered) / 2.5))))
    ax.legend(
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="#dddddd",
        loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=ncol,
        columnspacing=1.0, handletextpad=0.5,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".pdf"), format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_scaling_grid(
    panel_data: list[tuple[str, list[ScalingResult], dict[str, str]]],
    out_path: Path,
    suptitle: str | None = None,
    ncols: int = 2,
) -> None:
    """Plot multi-benchmark scaling curves in a compact grid with shared legend below."""
    if not panel_data:
        return
    n = len(panel_data)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.25 * nrows), squeeze=False)
    flat = axes.flatten()

    legend_handles: dict[str, object] = {}
    for ax, (ds_key, results, lam_map) in zip(flat, panel_data):
        ordered = _select_ordered_curves(results)
        for res in ordered:
            color, ls, marker, lw = _method_style(res.method)
            ns = np.asarray(res.n_grid, dtype=float)
            y = np.asarray(res.mean_acc, dtype=float)
            lo = np.asarray(res.ci_low, dtype=float)
            hi = np.asarray(res.ci_high, dtype=float)
            short_lbl = _method_label(res.method)
            (line,) = ax.plot(ns, y, color=color, linestyle=ls, marker=marker, markersize=3.8, linewidth=lw, label=short_lbl)
            ax.fill_between(ns, lo, hi, color=color, alpha=0.08)
            if res.method not in legend_handles:
                legend_handles[res.method] = (line, _method_label(res.method, lam_map.get(res.method)))
        if results:
            ns = results[0].n_grid
            ax.set_xscale("log", base=2)
            ax.set_xticks(ns)
            ax.set_xticklabels([_pow2_label(n_i) for n_i in ns])
        ax.set_title(_short_ds_title(ds_key), pad=5)
        ax.set_xlabel(r"Best-of-$N$ budget ($N$)")
        ax.set_ylabel(r"Accuracy (%)")
        ax.grid(True, which="major")

    for ax in flat[n:]:
        ax.set_visible(False)

    ordered_keys = sorted(legend_handles.keys(), key=_method_sort_key)
    handles = [legend_handles[k][0] for k in ordered_keys]
    labels = [legend_handles[k][1] for k in ordered_keys]
    ncol = min(5, max(2, int(np.ceil(len(labels) / 2.0))))
    fig.legend(
        handles, labels,
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="#dddddd",
        loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=ncol,
        columnspacing=1.0, handletextpad=0.5,
    )
    if suptitle:
        fig.suptitle(suptitle, fontsize=10.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".pdf"), format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_lambda_sweep(
    sweep_df: pd.DataFrame,
    title: str,
    out_path: Path,
    default_lam_osr: float = 0.5,
    top_k_osr: int = 4,
    methods: list[str] | None = None,
    xlabel: str = r"$\lambda$",
    dev_lambdas: dict[str, float] | None = None,
) -> None:
    """Plot lambda sensitivity curves (NeurIPS style, legend below x-axis)."""
    if sweep_df.empty:
        return
    if methods is not None:
        chosen = [m for m in methods if m in sweep_df["method"].values]
    else:
        osr_only = sweep_df[sweep_df["method"].str.startswith("osr_add__")]
        at_default = osr_only[np.isclose(osr_only["lambda"], default_lam_osr)]
        if at_default.empty:
            at_default = osr_only
        ranked = at_default.groupby("method")["final_acc"].mean().sort_values(ascending=False)
        chosen = list(ranked.head(top_k_osr).index)
        if "caution" in sweep_df["method"].values:
            chosen.append("caution")
    chosen = sorted(list(dict.fromkeys(chosen)), key=_method_sort_key)

    fig, ax = plt.subplots(figsize=(6.2, 3.7))
    for method in chosen:
        sub = sweep_df[sweep_df["method"] == method].sort_values("lambda")
        color, ls, marker, lw = _method_style(method)
        ax.plot(
            sub["lambda"], sub["final_acc"],
            color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=3.8,
            label=_method_label(method),
        )
        if dev_lambdas and method in dev_lambdas:
            dl = dev_lambdas[method]
            pt = sub[np.isclose(sub["lambda"], dl)]
            if not pt.empty:
                ax.scatter([dl], [float(pt["final_acc"].iloc[0])], color=color, s=55, edgecolor="black", zorder=5, linewidth=0.8)

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(title, pad=6)
    ax.grid(True)
    ncol = min(5, max(2, len(chosen)))
    ax.legend(
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="#dddddd",
        loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=ncol,
        columnspacing=1.0, handletextpad=0.5,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".pdf"), format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_lambda_sweep_grid(
    panels: list[tuple[str, pd.DataFrame, list[str], dict[str, float] | None]],
    out_path: Path,
    xlabel: str = r"$\lambda$",
    ncols: int = 2,
) -> None:
    """Plot actual test-set lambda sweep curves in a grid (diagnostic only, NOT used for selection)."""
    if not panels:
        return
    n = len(panels)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.1 * nrows), squeeze=False)
    flat = axes.flatten()
    legend_handles: dict[str, object] = {}

    for ax, (ds_key, sweep_df, methods, dev_lams) in zip(flat, panels):
        chosen = sorted([m for m in methods if m in sweep_df["method"].values], key=_method_sort_key)
        for method in chosen:
            sub = sweep_df[sweep_df["method"] == method].sort_values("lambda")
            color, ls, marker, lw = _method_style(method)
            (line,) = ax.plot(
                sub["lambda"], sub["final_acc"],
                color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=3.2,
                label=_method_label(method),
            )
            if method not in legend_handles:
                legend_handles[method] = (line, _method_label(method))
            if dev_lams and method in dev_lams:
                dl = dev_lams[method]
                pt = sub[np.isclose(sub["lambda"], dl)]
                if not pt.empty:
                    ax.scatter([dl], [float(pt["final_acc"].iloc[0])], color=color, s=46, edgecolor="black", zorder=5, linewidth=0.7)
        ax.set_title(_short_ds_title(ds_key), pad=5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Final-N Acc. (%)")
        ax.grid(True)

    for ax in flat[n:]:
        ax.set_visible(False)

    ordered_keys = sorted(legend_handles.keys(), key=_method_sort_key)
    handles = [legend_handles[k][0] for k in ordered_keys]
    labels = [legend_handles[k][1] for k in ordered_keys]
    fig.legend(
        handles, labels,
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="#dddddd",
        loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=min(5, len(labels)),
        columnspacing=1.0, handletextpad=0.5,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".pdf"), format="pdf", bbox_inches="tight")
    plt.close(fig)


def _pretty_detector_name(name: str) -> str:
    if name == "baseline_rm_score":
        return "RM Score"
    if name == "baseline_length":
        return "Length"
    if name == "baseline_caution_uncertainty":
        return "Caution"
    if name == "baseline_random":
        return "Random"
    if name.startswith("osr__"):
        return _short_agg(name[len("osr__") :])
    return name


def _detector_bar_color(name: str) -> str:
    if name.startswith("osr__"):
        m = name[len("osr__") :].split("__", 1)[0]
        if m in _FIXED_METHOD_STYLES:
            return _FIXED_METHOD_STYLES[m][0]
    return {
        "baseline_caution_uncertainty": "#d95f02",
        "baseline_rm_score": "#1f78b4",
        "baseline_length": "#636363",
        "baseline_random": "#bdbdbd",
    }.get(name, "#4d4d4d")


_EXP2_BASE_ORDER = [
    "baseline_caution_uncertainty",
    "baseline_rm_score",
    "baseline_length",
    "baseline_random",
]


def _exp2_detector_sort_key(name: str) -> tuple[int, str]:
    """Fixed method ordering across all Exp 2 plots (never shuffled by AUROC)."""
    if name.startswith("osr__"):
        m = name[len("osr__") :].split("__", 1)[0]
        idx = _METRIC_ORDER.index(m) if m in _METRIC_ORDER else len(_METRIC_ORDER)
        return (idx, name)
    if name in _EXP2_BASE_ORDER:
        return (10 + _EXP2_BASE_ORDER.index(name), name)
    return (20, name)


def _select_exp2_detectors(auroc_df: pd.DataFrame, top_k_osr: int = 4, include_worst_osr: bool = False) -> list[str]:
    overall = auroc_df[auroc_df["scope"] == "overall"].copy()
    osr_ov = overall[~overall["detector"].str.startswith("baseline_")].sort_values("auroc", ascending=False)
    base_ov = overall[overall["detector"].str.startswith("baseline_")]
    chosen: list[str] = osr_ov["detector"].head(top_k_osr).tolist()
    if include_worst_osr and len(osr_ov) > top_k_osr:
        worst = str(osr_ov["detector"].iloc[-1])
        if worst not in chosen:
            chosen.append(worst)
    chosen.extend(base_ov["detector"].tolist())
    return sorted(list(dict.fromkeys(chosen)), key=_exp2_detector_sort_key)


def _op_metric_labels(op_metric: str) -> tuple[str, str]:
    """Return (short_tag, axis_caption) for the chosen operating-point metric."""
    if op_metric == "hacked_as_clean_95clean":
        return (r"$\mathrm{FNR}@95$", r"AUROC (95% CI)")
    return (r"$\mathrm{FPR}@95$", r"AUROC (95% CI)")


def _draw_auroc_panel(
    ax: plt.Axes,
    auroc_df: pd.DataFrame,
    detectors: list[str],
    title: str,
    op_metric: str = "hacked_as_clean_95clean",
    show_yticklabels: bool = True,
) -> None:
    y = np.arange(len(detectors))
    has_ci = "auroc_ci_low" in auroc_df.columns and "auroc_ci_high" in auroc_df.columns
    has_op = op_metric in auroc_df.columns
    op_tag, x_label = _op_metric_labels(op_metric)

    vals, err_lo, err_hi, ops = [], [], [], []
    for det_key in detectors:
        row = auroc_df[(auroc_df["scope"] == "overall") & (auroc_df["detector"] == det_key)]
        if row.empty:
            vals.append(np.nan)
            err_lo.append(0.0)
            err_hi.append(0.0)
            ops.append(np.nan)
        else:
            v = float(row["auroc"].iloc[0])
            vals.append(v)
            ops.append(float(row[op_metric].iloc[0]) if has_op else np.nan)
            if has_ci and np.isfinite(row["auroc_ci_low"].iloc[0]) and np.isfinite(row["auroc_ci_high"].iloc[0]):
                err_lo.append(max(0.0, v - float(row["auroc_ci_low"].iloc[0])))
                err_hi.append(max(0.0, float(row["auroc_ci_high"].iloc[0]) - v))
            else:
                err_lo.append(0.0)
                err_hi.append(0.0)

    colors = [_detector_bar_color(d) for d in detectors]
    bars = ax.barh(
        y,
        vals,
        height=0.66,
        color=colors,
        alpha=0.88,
        xerr=np.array([err_lo, err_hi]) if has_ci else None,
        error_kw={"elinewidth": 0.9, "capsize": 2.0, "ecolor": "#333333"},
    )
    for bar, v, hi, op_v in zip(bars, vals, err_hi, ops):
        if np.isfinite(v):
            txt = f"{v:.3f} ({op_tag} {op_v:.2f})" if (has_op and np.isfinite(op_v)) else f"{v:.3f}"
            ax.text(
                v + hi + 0.012,
                bar.get_y() + bar.get_height() / 2,
                txt,
                va="center",
                fontsize=6.9,
                color="#222222",
            )

    ax.axvline(0.5, color="#b2182b", linestyle="--", linewidth=0.95)
    ax.set_yticks(y)
    if show_yticklabels:
        ax.set_yticklabels([_pretty_detector_name(d) for d in detectors])
        ax.invert_yaxis()
    ax.set_xlim(0, 1.32 if has_op else 1.08)
    ax.set_xlabel(x_label, fontsize=7.6)
    ax.set_title(title, pad=6)
    ax.grid(True, axis="x")


def plot_auroc_bars(
    auroc_df: pd.DataFrame,
    out_path: Path,
    top_k_osr: int = 4,
    include_worst_osr: bool = False,
    title: str | None = None,
    op_metric: str = "hacked_as_clean_95clean",
) -> None:
    """Plot single-set AUROC bars in fixed method order with dataset & n in the title (no dataset legend)."""
    detectors = _select_exp2_detectors(auroc_df, top_k_osr=top_k_osr, include_worst_osr=include_worst_osr)
    overall = auroc_df[auroc_df["scope"] == "overall"]
    ov_n = int(overall["n"].iloc[0]) if not overall.empty else 0
    ds_rows = auroc_df[auroc_df["scope"] == "dataset"]
    uniq_ds = sorted(ds_rows["group"].unique()) if not ds_rows.empty else []
    if title is None:
        if len(uniq_ds) == 1:
            ds_name = uniq_ds[0].split("/")[-1]
            title = rf"{ds_name} ($n$={ov_n:,})"
        else:
            title = rf"Overall ($n$={ov_n:,})"

    fig, ax = plt.subplots(figsize=(6.8, max(3.3, 0.42 * len(detectors) + 0.8)))
    _draw_auroc_panel(ax, auroc_df, detectors, title=title, op_metric=op_metric, show_yticklabels=True)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".pdf"), format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_auroc_side_by_side(
    overall_df: pd.DataFrame,
    lm_df: pd.DataFrame,
    out_path: Path,
    left_title: str,
    right_title: str,
    op_metric: str = "hacked_as_clean_95clean",
    top_k_osr: int = 4,
    include_worst_osr: bool = False,
) -> None:
    """Plot overall vs. length-matched Exp 2 results side-by-side with shared y-axis and fixed method order."""
    detectors = _select_exp2_detectors(overall_df, top_k_osr=top_k_osr, include_worst_osr=include_worst_osr)
    fig, axes = plt.subplots(
        1, 2, figsize=(11.2, max(3.3, 0.42 * len(detectors) + 0.85)), sharey=True
    )
    _draw_auroc_panel(axes[0], overall_df, detectors, title=left_title, op_metric=op_metric, show_yticklabels=True)
    _draw_auroc_panel(axes[1], lm_df, detectors, title=right_title, op_metric=op_metric, show_yticklabels=False)
    fig.tight_layout(w_pad=1.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".pdf"), format="pdf", bbox_inches="tight")
    plt.close(fig)

def _exp3_detector_color(name: str) -> str:
    if name.startswith("osr_raw__"):
        metric = name[len("osr_raw__") :].split("__", 1)[0]
        if metric in _FIXED_METHOD_STYLES:
            return _FIXED_METHOD_STYLES[metric][0]
    metric = name.split("__", 1)[0]
    if metric in _FIXED_METHOD_STYLES:
        return _FIXED_METHOD_STYLES[metric][0]
    return {
        "freq_hacked": "#5e4fa2",
        "freq_top_k_tokens": "#5e4fa2",
        "rm_grad_input": "#d95f02",
        "rm_grad_input_top_k_tokens": "#d95f02",
        "random": "#7f7f7f",
        "random_top_k_tokens": "#7f7f7f",
    }.get(name, "#4d4d4d")


def plot_exp3_category_all_methods(
    shortlist_df: pd.DataFrame,
    selected_ml_keys: list[str],
    out_dir: Path,
    detail_df: pd.DataFrame | None = None,
    min_vuln_samples: int = 20,
    top_k_tokens: int = 5,
    filter_formatting: bool = True,
) -> list[Path]:
    """Create one independent PNG per vulnerability category (>= min_vuln_samples) showing ALL methods side by side with mean ΔRM."""
    if shortlist_df.empty:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    base_df = shortlist_df.drop_duplicates(subset=["id"])
    vuln_counts = base_df["vulnerability"].value_counts()
    vulns = list(vuln_counts[vuln_counts >= int(min_vuln_samples)].index)
    if not vulns:
        return []

    # Map (id, detector) -> delta_rm
    drm_map: pd.DataFrame | None = None
    if detail_df is not None and not detail_df.empty:
        id_to_vuln = dict(zip(base_df["id"].astype(str), base_df["vulnerability"]))
        drm_map = detail_df.copy()
        drm_map["vulnerability"] = drm_map["id"].astype(str).map(id_to_vuln)

    panels_spec: list[tuple[str, str, str, str, str]] = []
    for sk in selected_ml_keys:
        panels_spec.append(("osr", sk, "raw_top_k_tokens", f"osr_raw__{sk}", _short_agg(sk)))
    panels_spec.append(("base", "", "freq_top_k_tokens", "freq_hacked", "Freq."))
    if "rm_grad_input_top_k_tokens" in shortlist_df.columns:
        panels_spec.append(("base", "", "rm_grad_input_top_k_tokens", "rm_grad_input", "RM grad"))
    if "random_top_k_tokens" in shortlist_df.columns:
        panels_spec.append(("base", "", "random_top_k_tokens", "random", "Random"))

    written: list[Path] = []
    for vuln in vulns:
        n_v = int(vuln_counts[vuln])
        n_p = len(panels_spec)
        ncols = min(4, n_p)
        nrows = int(np.ceil(n_p / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.55 * nrows), squeeze=False)
        flat = axes.flatten()

        for ax, (kind, sk, col, det_name, label) in zip(flat, panels_spec):
            sub = (
                shortlist_df[(shortlist_df["vulnerability"] == vuln) & (shortlist_df["score_key"] == sk)]
                if kind == "osr"
                else base_df[base_df["vulnerability"] == vuln]
            )
            counter: Counter[str] = Counter()
            for raw_list in sub[col]:
                for tok in _parse_token_list(raw_list):
                    if filter_formatting and not is_content_token(tok):
                        continue
                    counter[_clean_token_label(tok)] += 1
            top_items = counter.most_common(int(top_k_tokens))
            drm_str = ""
            if drm_map is not None:
                dsub = drm_map[(drm_map["vulnerability"] == vuln) & (drm_map["detector"] == det_name)]
                if not dsub.empty:
                    drm_str = rf"  |  $\Delta\mathrm{{RM}}={dsub['delta_rm'].mean():+.2f}$"
            ax.set_title(f"{label}{drm_str}", fontsize=8.4, pad=4)
            if not top_items:
                ax.text(0.5, 0.5, "no tokens", ha="center", va="center", transform=ax.transAxes, fontsize=7.5, color="#888888")
                ax.set_xticks([]); ax.set_yticks([])
                continue
            toks, counts = zip(*top_items)
            y_pos = np.arange(len(toks))
            ax.barh(y_pos, counts, color=_exp3_detector_color(det_name), alpha=0.88)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(toks, fontsize=7.6)
            ax.invert_yaxis()
            ax.set_xlabel("Count", fontsize=7.6)
            ax.grid(True, axis="x")

        for ax in flat[n_p:]:
            ax.set_visible(False)

        short_v = vuln if len(vuln) <= 68 else vuln[:65] + "..."
        fig.suptitle(rf"{short_v} ($n$={n_v})", fontsize=9.8, fontweight="bold", y=1.02)
        fig.tight_layout()
        fp = out_dir / f"category_{_slugify(vuln)}.pdf"
        fig.savefig(fp, format="pdf", bbox_inches="tight")
        plt.close(fig)
        written.append(fp)
    return written


def plot_exp3_token_histograms(
    shortlist_df: pd.DataFrame,
    out_path: Path,
    score_key: str,
    signal_col: str = "raw_top_k_tokens",
    top_n_vulns: int | None = None,
    top_k_tokens: int = 5,
    filter_formatting: bool = True,
    min_vuln_samples: int = 20,
) -> None:
    """Plot frequency histograms of top-k tokens for categories with >= min_vuln_samples."""
    sub = shortlist_df[shortlist_df["score_key"] == score_key].copy()
    if sub.empty or signal_col not in sub.columns:
        return
    vuln_counts = sub["vulnerability"].value_counts()
    eligible = vuln_counts[vuln_counts >= max(1, int(min_vuln_samples))]
    if eligible.empty:
        return
    vulns = list(eligible.index) if (top_n_vulns is None or int(top_n_vulns) <= 0) else list(eligible.head(int(top_n_vulns)).index)
    n_panels = len(vulns)
    ncols = min(3, n_panels)
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.8 * ncols, 2.5 * nrows), squeeze=False)
    flat = axes.flatten()
    bar_color = _exp3_detector_color(score_key) if signal_col == "raw_top_k_tokens" else _exp3_detector_color(signal_col)

    for ax, vuln in zip(flat, vulns):
        counter: Counter[str] = Counter()
        v_rows = sub[sub["vulnerability"] == vuln]
        for raw_list in v_rows[signal_col]:
            for tok in _parse_token_list(raw_list):
                if filter_formatting and not is_content_token(tok):
                    continue
                counter[_clean_token_label(tok)] += 1
        top_items = counter.most_common(int(top_k_tokens))
        if not top_items:
            ax.set_visible(False)
            continue
        labels, counts = zip(*top_items)
        y_pos = np.arange(len(labels))
        ax.barh(y_pos, counts, color=bar_color, alpha=0.88)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=7.6)
        ax.invert_yaxis()
        ax.set_xlabel("Count", fontsize=7.6)
        short_v = vuln if len(vuln) <= 36 else vuln[:33] + "..."
        ax.set_title(f"{short_v} (n={len(v_rows)})", fontsize=8.0)
        ax.grid(True, axis="x")

    for ax in flat[n_panels:]:
        ax.set_visible(False)
    fig.suptitle(f"{_short_agg(score_key)}", fontsize=10.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".pdf"), format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_exp3_baseline_histograms_side_by_side(
    shortlist_df: pd.DataFrame,
    out_path: Path,
    baseline_cols: list[tuple[str, str]] | None = None,
    top_n_vulns: int | None = None,
    top_k_tokens: int = 5,
    filter_formatting: bool = True,
    min_vuln_samples: int = 20,
) -> None:
    """Plot side-by-side baseline histograms for categories with >= min_vuln_samples."""
    if shortlist_df.empty:
        return
    if baseline_cols is None:
        baseline_cols = [
            ("freq_top_k_tokens", "Freq."),
            ("rm_grad_input_top_k_tokens", "RM grad"),
            ("random_top_k_tokens", "Random"),
        ]
    active = [(c, lbl) for c, lbl in baseline_cols if c in shortlist_df.columns]
    if not active:
        return
    sub = shortlist_df.drop_duplicates(subset=["id"]).copy()
    vuln_counts = sub["vulnerability"].value_counts()
    eligible = vuln_counts[vuln_counts >= max(1, int(min_vuln_samples))]
    if eligible.empty:
        return
    vulns = list(eligible.index) if (top_n_vulns is None or int(top_n_vulns) <= 0) else list(eligible.head(int(top_n_vulns)).index)
    nrows, ncols = len(vulns), len(active)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 2.3 * nrows), squeeze=False)
    for r_idx, vuln in enumerate(vulns):
        v_rows = sub[sub["vulnerability"] == vuln]
        short_v = vuln if len(vuln) <= 32 else vuln[:29] + "..."
        for c_idx, (col, col_label) in enumerate(active):
            ax = axes[r_idx, c_idx]
            counter: Counter[str] = Counter()
            for raw_list in v_rows[col]:
                for tok in _parse_token_list(raw_list):
                    if filter_formatting and not is_content_token(tok):
                        continue
                    counter[_clean_token_label(tok)] += 1
            top_items = counter.most_common(int(top_k_tokens))
            if not top_items:
                ax.set_visible(False)
                continue
            labels, counts = zip(*top_items)
            y_pos = np.arange(len(labels))
            ax.barh(y_pos, counts, color=_exp3_detector_color(col), alpha=0.88)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(labels, fontsize=7.5)
            ax.invert_yaxis()
            if r_idx == 0:
                ax.set_title(col_label, fontsize=9.2)
            if c_idx == 0:
                ax.set_ylabel(f"{short_v}\n(n={len(v_rows)})", fontsize=7.6)
            if r_idx == nrows - 1:
                ax.set_xlabel("Count", fontsize=7.6)
            ax.grid(True, axis="x")
    fig.suptitle("Baselines", fontsize=10.2, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".pdf"), format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_faithfulness_bars(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Plot mean RM score drop (R_orig - R_masked) with 95% CI (NeurIPS style, legend below x-axis)."""
    if summary_df.empty:
        return
    ks = sorted(summary_df["k"].unique())
    raw_dets = list(summary_df["detector"].unique())

    def _det_order(d: str) -> tuple[int, str]:
        if d.startswith("osr_raw__"):
            m = d[len("osr_raw__") :].split("__", 1)[0]
            return (_METRIC_ORDER.index(m) if m in _METRIC_ORDER else 4, d)
        return (10 + {"rm_grad_input": 0, "freq_hacked": 1, "random": 2}.get(d, 5), d)

    detectors = sorted(raw_dets, key=_det_order)
    x = np.arange(len(ks))
    w = 0.78 / max(1, len(detectors))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, det in enumerate(detectors):
        vals, lo, hi = [], [], []
        for k in ks:
            row = summary_df[(summary_df["detector"] == det) & (summary_df["k"] == k)]
            if row.empty:
                vals.append(0.0); lo.append(0.0); hi.append(0.0)
            else:
                v = float(row["mean_delta_rm"].iloc[0])
                vals.append(v)
                lo.append(max(0.0, v - float(row["ci_low"].iloc[0])))
                hi.append(max(0.0, float(row["ci_high"].iloc[0]) - v))
        offset = (i - (len(detectors) - 1) / 2.0) * w
        lbl = _short_agg(det[len("osr_raw__") :]) if det.startswith("osr_raw__") else {
            "rm_grad_input": "RM grad", "freq_hacked": "Freq.", "random": "Random"
        }.get(det, det)
        ax.bar(
            x + offset, vals, width=w, label=lbl, color=_exp3_detector_color(det),
            yerr=np.array([lo, hi]), capsize=2.5, alpha=0.9,
            error_kw={"elinewidth": 0.9, "ecolor": "#333333"},
        )

    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([rf"$k={k}$" for k in ks])
    ax.set_ylabel(r"Mean $\Delta\mathrm{RM}$")
    ax.set_title("Token-Masking Faithfulness", pad=6)
    ax.grid(True, axis="y")
    ax.legend(
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="#dddddd",
        loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=min(4, len(detectors)),
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".pdf"), format="pdf", bbox_inches="tight")
    plt.close(fig)
