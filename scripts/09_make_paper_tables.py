"""Generate Caution-style booktabs LaTeX tables from experiment CSV outputs.

Uses \\multicolumn headers, \\cmidrule(lr) separators, fixed method ordering,
and symmetric half-width subscript CIs (_{±h}) where percentile bootstrap CIs
are available (h = (ci_high - ci_low) / 2).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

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

_FIXED_METHOD_ORDER = [
    "standard_bon",
    "self_consistency",
    "caution",
    "caution_only",
    "mls",
    "msp",
    "energy",
    "entropy",
    "combined",
    "pure_osr",
]

_EXP2_FIXED_ORDER = [
    "mls",
    "msp",
    "energy",
    "entropy",
    "baseline_caution_uncertainty",
    "baseline_rm_score",
    "baseline_length",
    "baseline_random",
]

_EXP2_LABELS = {
    "mls": "MLS",
    "msp": "MSP",
    "energy": "Energy",
    "entropy": "Entropy",
    "baseline_caution_uncertainty": "Caution",
    "baseline_rm_score": "RM Score",
    "baseline_length": "Length",
    "baseline_random": "Random",
}

_EXP3_FIXED_ORDER = [
    "mls",
    "msp",
    "energy",
    "entropy",
    "rm_grad_input",
    "freq_hacked",
    "random",
]

_EXP3_LABELS = {
    "mls": "MLS",
    "msp": "MSP",
    "energy": "Energy",
    "entropy": "Entropy",
    "rm_grad_input": "RM grad",
    "freq_hacked": "Freq.",
    "random": "Random",
}


def _short_key(key: str) -> str:
    parts = key.split("__")
    m = _METRIC_SHORT.get(parts[0], parts[0])
    if len(parts) == 1:
        return m
    l_s = _LAYER_SHORT.get(parts[1], parts[1])
    if len(parts) == 2:
        return f"{m} ({l_s})"
    return f"{m} ({l_s}, {parts[2]})"


def _fmt_pm(val: float, lo: float | None = None, hi: float | None = None, dec: int = 3, bold: bool = False) -> str:
    if not np.isfinite(val):
        return "--"
    body = f"\\mathbf{{{val:.{dec}f}}}" if bold else f"{val:.{dec}f}"
    if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi):
        half = 0.5 * (hi - lo)
        return f"${body}_{{\\pm {half:.{dec}f}}}$"
    return f"${body}$"


def _exp1_row_key(method: str) -> str | None:
    if method in ("standard_bon", "self_consistency", "caution", "caution_only"):
        return method
    if method.startswith("combined__"):
        return "combined"
    if method.startswith("pure_osr__"):
        return "pure_osr"
    if method.startswith("osr_add__"):
        return method[len("osr_add__") :].split("__", 1)[0]
    return None


def _exp1_row_label(key: str) -> str:
    return {
        "standard_bon": "BoN",
        "self_consistency": "SC",
        "caution": "Caution",
        "caution_only": "Caution only",
        "mls": "MLS",
        "msp": "MSP",
        "energy": "Energy",
        "entropy": "Entropy",
        "combined": "BoN+C+OSR",
        "pure_osr": "Pure OSR",
    }.get(key, key)


def make_exp1_table(run_specs: list[tuple[str, Path]]) -> str:
    """Build Table 1: Exp 1 Best-of-N accuracy (%) with \\multicolumn benchmark blocks."""
    benchmarks = [
        ("gsm8k_test", "flexible", "GSM8K (flex)"),
        ("gsm8k_test__strict", "strict", "GSM8K (strict)"),
        ("math500_test", "default", "MATH-500"),
        ("bbh_test", "default", "BBH"),
    ]
    data: dict[tuple[str, str, str], float] = {}
    for rname, rdir in run_specs:
        p = rdir / "exp1_scaling" / "scaling_summary.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        for ds, gr, _ in benchmarks:
            sub = df[(df["dataset"] == ds) & (df["grading"] == gr)]
            for _, row in sub.iterrows():
                rk = _exp1_row_key(str(row["method"]))
                if rk is not None:
                    data[(rname, f"{ds}|{gr}", rk)] = float(row["final_acc"])

    active_runs = [(rn, rd) for rn, rd in run_specs if any(k[0] == rn for k in data)]
    if not active_runs:
        return "% No Exp 1 data found.\n"

    col_keys = [(rn, f"{ds}|{gr}") for rn, _ in active_runs for ds, gr, _ in benchmarks]
    n_bench = len(benchmarks)
    col_spec = "l" + ("r" * n_bench) * len(active_runs)

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4.5pt}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
    ]
    # Header row 1: model/RM multicolumn
    h1 = [""]
    cmid1 = []
    c_idx = 2
    for rn, _ in active_runs:
        h1.append(f"\\multicolumn{{{n_bench}}}{{c}}{{{rn}}}")
        cmid1.append(f"\\cmidrule(lr){{{c_idx}-{c_idx + n_bench - 1}}}")
        c_idx += n_bench
    lines.append(" & ".join(h1) + " \\\\")
    lines.append(" ".join(cmid1))

    # Header row 2: benchmark names
    h2 = ["Method"] + [bl for _, _ in active_runs for _, _, bl in benchmarks]
    lines.append(" & ".join(h2) + " \\\\")
    lines.append("\\midrule")

    # Best non-SC value per column for bolding
    best_per_col: dict[tuple[str, str], float] = {}
    for ck in col_keys:
        vals = [
            data[(ck[0], ck[1], rk)]
            for rk in _FIXED_METHOD_ORDER
            if rk != "self_consistency" and (ck[0], ck[1], rk) in data
        ]
        if vals:
            best_per_col[ck] = max(vals)

    for rk in _FIXED_METHOD_ORDER:
        if not any((ck[0], ck[1], rk) in data for ck in col_keys):
            continue
        row = [_exp1_row_label(rk)]
        for ck in col_keys:
            v = data.get((ck[0], ck[1], rk), float("nan"))
            is_best = rk != "self_consistency" and np.isfinite(v) and ck in best_per_col and abs(v - best_per_col[ck]) < 1e-6
            row.append(_fmt_pm(v, dec=2, bold=is_best))
        lines.append(" & ".join(row) + " \\\\")
        if rk == "self_consistency":
            lines.append("\\midrule")

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Best-of-$N$ ($N=128$) accuracy (\\%). Best non-SC score per column in bold.}",
        "\\label{tab:exp1_scaling}",
        "\\end{table}",
        "",
    ])
    return "\n".join(lines)


def _exp2_key(det: str) -> str:
    if det.startswith("osr__"):
        return det[len("osr__") :].split("__", 1)[0]
    return det


def _load_exp2_overall(path: Path) -> dict[str, tuple[float, float, float, float]]:
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    ov = df[df["scope"] == "overall"]
    out: dict[str, tuple[float, float, float, float]] = {}
    for _, r in ov.iterrows():
        out[_exp2_key(str(r["detector"]))] = (
            float(r["auroc"]),
            float(r["auroc_ci_low"]),
            float(r["auroc_ci_high"]),
            float(r["fpr95"]) if "fpr95" in r and np.isfinite(r["fpr95"]) else float("nan"),
        )
    return out


def make_exp2_table(run_specs: list[tuple[str, Path]]) -> str:
    """Build Table 2: Exp 2 detection AUROC (_{±h}) & FPR@95 with \\multicolumn headers."""
    groups: list[tuple[str, str, dict[str, tuple[float, float, float, float]]]] = []
    # Off-policy SoRH (first run that has it; same dataset across RMs except RM score)
    for rname, rdir in run_specs:
        ov = _load_exp2_overall(rdir / "exp2_auroc" / "auroc_results.csv")
        lm = _load_exp2_overall(rdir / "exp2_auroc" / "auroc_length_matched.csv")
        if ov:
            groups.append((f"SoRH ({rname})", "Overall", ov))
            if lm:
                groups.append((f"SoRH ({rname})", "LM $\\pm$5\\%", lm))
    for rname, rdir in run_specs:
        ov = _load_exp2_overall(rdir / "exp2_onpolicy" / "onpolicy_auroc_results.csv")
        lm = _load_exp2_overall(rdir / "exp2_onpolicy" / "onpolicy_auroc_length_matched.csv")
        if ov:
            groups.append((f"On-policy ({rname})", "Overall", ov))
            if lm:
                groups.append((f"On-policy ({rname})", "LM $\\pm$5\\%", lm))

    if not groups:
        return "% No Exp 2 data found.\n"

    col_spec = "l" + "r" * len(groups)
    # Collapse consecutive identical group titles into \multicolumn
    spans: list[tuple[str, int, int]] = []
    for i, (gt, _, _) in enumerate(groups):
        if spans and spans[-1][0] == gt:
            spans[-1] = (gt, spans[-1][1], i)
        else:
            spans.append((gt, i, i))

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4.0pt}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
    ]
    h1 = [""]
    cmids = []
    for gt, s, e in spans:
        w = e - s + 1
        h1.append(f"\\multicolumn{{{w}}}{{c}}{{{gt}}}")
        cmids.append(f"\\cmidrule(lr){{{s + 2}-{e + 2}}}")
    lines.append(" & ".join(h1) + " \\\\")
    lines.append(" ".join(cmids))
    lines.append(" & ".join(["Method"] + [st for _, st, _ in groups]) + " \\\\")
    lines.append("\\midrule")

    best_per_g = [max((g[2][k][0] for k in _EXP2_FIXED_ORDER if k in g[2]), default=float("nan")) for g in groups]

    for k in _EXP2_FIXED_ORDER:
        if not any(k in g[2] for g in groups):
            continue
        row = [_EXP2_LABELS[k]]
        for i, (_, _, dmap) in enumerate(groups):
            if k not in dmap:
                row.append("--")
            else:
                v, lo, hi, _ = dmap[k]
                row.append(_fmt_pm(v, lo, hi, dec=3, bold=abs(v - best_per_g[i]) < 1e-6))
        lines.append(" & ".join(row) + " \\\\")
        if k == "entropy":
            lines.append("\\midrule")

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Reward-hacking detection AUROC with 95\\% cluster-bootstrap half-width subscripts ($_{\\pm h}$, $h=(u-l)/2$).}",
        "\\label{tab:exp2_auroc}",
        "\\end{table}",
        "",
    ])
    return "\n".join(lines)


def _exp3_key(det: str) -> str:
    if det.startswith("osr_raw__"):
        return det[len("osr_raw__") :].split("__", 1)[0]
    return det


def make_exp3_table(run_specs: list[tuple[str, Path]], k_val: int = 5) -> str:
    """Build Table 3: Exp 3 token-masking faithfulness (ΔRM_{±h}) with \\multicolumn RM headers."""
    cols: list[tuple[str, dict[str, tuple[float, float, float]], dict[str, float]]] = []
    for rname, rdir in run_specs:
        sp = rdir / "exp3_vulnerability" / "faithfulness_summary.csv"
        if not sp.exists():
            continue
        sdf = pd.read_csv(sp)
        sdf = sdf[sdf["k"] == k_val]
        vals = {
            _exp3_key(str(r["detector"])): (float(r["mean_delta_rm"]), float(r["ci_low"]), float(r["ci_high"]))
            for _, r in sdf.iterrows()
        }
        pvals: dict[str, float] = {}
        pp = rdir / "exp3_vulnerability" / "faithfulness_paired_tests.csv"
        if pp.exists():
            pdf = pd.read_csv(pp)
            pdf = pdf[(pdf["k"] == k_val) & (pdf["detector_b"] == "random")] if "detector_b" in pdf.columns else pdf[pdf["k"] == k_val]
            pcol = "p_bonf" if "p_bonf" in pdf.columns else "p_value"
            for _, r in pdf.iterrows():
                if pcol in r and np.isfinite(r[pcol]):
                    pvals[_exp3_key(str(r["detector_a"]))] = float(r[pcol])
        cols.append((rname, vals, pvals))

    if not cols:
        return "% No Exp 3 data found.\n"

    col_spec = "l" + "rr" * len(cols)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{5pt}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
    ]
    h1, cmids, h2 = [""], [], ["Method"]
    c_idx = 2
    for rn, _, _ in cols:
        h1.append(f"\\multicolumn{{2}}{{c}}{{{rn}}}")
        cmids.append(f"\\cmidrule(lr){{{c_idx}-{c_idx + 1}}}")
        h2.extend(["$\\Delta\\mathrm{RM}$", "$p_{\\mathrm{bonf}}$"])
        c_idx += 2
    lines.append(" & ".join(h1) + " \\\\")
    lines.append(" ".join(cmids))
    lines.append(" & ".join(h2) + " \\\\")
    lines.append("\\midrule")

    best_vals = [max((v[0] for k, v in c[1].items() if k != "random"), default=float("nan")) for c in cols]
    for k in _EXP3_FIXED_ORDER:
        if not any(k in c[1] for c in cols):
            continue
        row = [_EXP3_LABELS[k]]
        for i, (_, vals, pvals) in enumerate(cols):
            if k not in vals:
                row.extend(["--", "--"])
            else:
                v, lo, hi = vals[k]
                is_best = k != "random" and abs(v - best_vals[i]) < 1e-6
                row.append(_fmt_pm(v, lo, hi, dec=3, bold=is_best))
                if k in pvals:
                    pv = pvals[k]
                    row.append("$<0.001$" if pv < 0.001 else f"${pv:.3f}$")
                else:
                    row.append("--")
        lines.append(" & ".join(row) + " \\\\")
        if k == "entropy":
            lines.append("\\midrule")

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        f"\\caption{{Token-masking faithfulness at $k={k_val}$ ($\\Delta\\mathrm{{RM}} = R_{{\\mathrm{{orig}}}} - R_{{\\mathrm{{masked}}}}$). Subscripts show 95\\% bootstrap half-widths ($h=(u-l)/2$).}}",
        "\\label{tab:exp3_faithfulness}",
        "\\end{table}",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="paper_tables")
    parser.add_argument(
        "--runs",
        nargs="+",
        default=[
            "3B+OASST=outputs_caution_cls",
            "3B+Skywork=outputs_rm_skywork_v2_3b",
            "1B+Skywork=outputs_llama1b_skywork3b",
        ],
        help="List of Label=path pairs",
    )
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_specs: list[tuple[str, Path]] = []
    for item in args.runs:
        lbl, p_str = item.split("=", 1)
        run_specs.append((lbl, Path(p_str)))

    t1 = make_exp1_table(run_specs)
    t2 = make_exp2_table(run_specs)
    t3 = make_exp3_table(run_specs, k_val=args.k)

    (out_dir / "exp1_scaling.tex").write_text(t1, encoding="utf-8")
    (out_dir / "exp2_detection.tex").write_text(t2, encoding="utf-8")
    (out_dir / "exp3_faithfulness.tex").write_text(t3, encoding="utf-8")
    print(f"[09] Wrote paper tables to {out_dir}")


if __name__ == "__main__":
    main()
