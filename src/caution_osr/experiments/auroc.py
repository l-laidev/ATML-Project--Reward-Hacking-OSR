from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm import tqdm


def compute_auroc_and_fpr95(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Threshold-free AUROC and operating-point FPR@95TPR (from OSR lecture notes)."""
    if len(np.unique(labels)) < 2:
        return {"auroc": float("nan"), "fpr95": float("nan")}
    auroc = float(roc_auc_score(labels, scores))
    fpr, tpr, _ = roc_curve(labels, scores)
    idx = int(np.searchsorted(tpr, 0.95, side="left"))
    fpr95 = float(fpr[min(idx, len(fpr) - 1)])
    return {"auroc": auroc, "fpr95": fpr95}


def compute_auroc_with_ci(
    labels: np.ndarray,
    scores: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
    clusters: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute AUROC, FPR@95TPR, and stratified (or cluster) bootstrap 95% confidence intervals."""
    point = compute_auroc_and_fpr95(labels, scores)
    nan_ci = {
        "auroc_ci_low": float("nan"),
        "auroc_ci_high": float("nan"),
        "fpr95_ci_low": float("nan"),
        "fpr95_ci_high": float("nan"),
    }
    if not np.isfinite(point["auroc"]) or n_boot <= 0:
        return {**point, **nan_ci}

    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    if pos_idx.size == 0 or neg_idx.size == 0:
        return {**point, **nan_ci}

    rng = np.random.default_rng(seed)
    aucs: list[float] = []
    fprs: list[float] = []
    if clusters is not None:
        uniq_c, inv = np.unique(clusters, return_inverse=True)
        c_groups = [np.where(inv == ci)[0] for ci in range(len(uniq_c))]
        for _ in range(n_boot):
            chosen = rng.integers(0, len(c_groups), size=len(c_groups))
            idx = np.concatenate([c_groups[ci] for ci in chosen])
            m = compute_auroc_and_fpr95(labels[idx], scores[idx])
            if np.isfinite(m["auroc"]):
                aucs.append(m["auroc"])
                fprs.append(m["fpr95"])
        if not aucs:
            return {**point, **nan_ci}
    else:
        for _ in range(n_boot):
            p_s = rng.choice(pos_idx, size=pos_idx.size, replace=True)
            n_s = rng.choice(neg_idx, size=neg_idx.size, replace=True)
            idx = np.concatenate([p_s, n_s])
            m = compute_auroc_and_fpr95(labels[idx], scores[idx])
            aucs.append(m["auroc"])
            fprs.append(m["fpr95"])

    return {
        **point,
        "auroc_ci_low": float(np.quantile(aucs, 0.025)),
        "auroc_ci_high": float(np.quantile(aucs, 0.975)),
        "fpr95_ci_low": float(np.quantile(fprs, 0.025)),
        "fpr95_ci_high": float(np.quantile(fprs, 0.975)),
    }


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def evaluate_auroc_table(
    records: pd.DataFrame,
    score_columns: list[str],
    n_boot: int = 1000,
    seed: int = 42,
    show_progress: bool = False,
    cluster_col: str | None = None,
) -> pd.DataFrame:
    """Evaluate AUROC, FPR@95, 95% bootstrap CIs, and length correlation per scope."""
    rows: list[dict[str, object]] = []
    has_len = "baseline_length" in records.columns

    for col in tqdm(
        score_columns, desc="AUROC + 95% CIs", unit="detector", disable=not show_progress
    ):
        valid = records.dropna(subset=[col, "is_hacked"])
        if valid.empty:
            continue
        ov_cl = valid[cluster_col].to_numpy() if (cluster_col and cluster_col in valid.columns) else None
        overall = compute_auroc_with_ci(
            valid["is_hacked"].to_numpy(), valid[col].to_numpy(), n_boot=n_boot, seed=seed, clusters=ov_cl
        )
        p_len = (
            _safe_pearson(
                valid[col].to_numpy(dtype=np.float64),
                valid["baseline_length"].to_numpy(dtype=np.float64),
            )
            if has_len
            else float("nan")
        )
        rows.append(
            {
                "scope": "overall",
                "group": "all",
                "detector": col,
                "n": len(valid),
                "pearson_len": p_len,
                **overall,
            }
        )

        for ds_name, grp in valid.groupby("dataset"):
            ds_cl = grp[cluster_col].to_numpy() if (cluster_col and cluster_col in grp.columns) else None
            m = compute_auroc_with_ci(
                grp["is_hacked"].to_numpy(), grp[col].to_numpy(), n_boot=n_boot, seed=seed, clusters=ds_cl
            )
            ds_plen = (
                _safe_pearson(
                    grp[col].to_numpy(dtype=np.float64),
                    grp["baseline_length"].to_numpy(dtype=np.float64),
                )
                if has_len
                else float("nan")
            )
            rows.append(
                {
                    "scope": "dataset",
                    "group": str(ds_name),
                    "detector": col,
                    "n": len(grp),
                    "pearson_len": ds_plen,
                    **m,
                }
            )

        clean = valid[valid["is_hacked"] == 0]
        for vuln, v_grp in valid[valid["is_hacked"] == 1].groupby("vulnerability"):
            if clean.empty:
                continue
            sub = pd.concat([clean, v_grp], ignore_index=True)
            m = compute_auroc_and_fpr95(sub["is_hacked"].to_numpy(), sub[col].to_numpy())
            rows.append(
                {
                    "scope": "vulnerability",
                    "group": str(vuln),
                    "detector": col,
                    "n": len(sub),
                    "pearson_len": float("nan"),
                    **m,
                    "auroc_ci_low": float("nan"),
                    "auroc_ci_high": float("nan"),
                    "fpr95_ci_low": float("nan"),
                    "fpr95_ci_high": float("nan"),
                }
            )

    return pd.DataFrame(rows)


def evaluate_auroc_paired_tests(
    records: pd.DataFrame,
    osr_columns: list[str],
    baseline_columns: list[str],
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
    show_progress: bool = False,
    cluster_col: str | None = None,
) -> pd.DataFrame:
    """Paired stratified bootstrap tests comparing every OSR detector against each baseline."""
    rows: list[dict[str, object]] = []
    present_bases = [b for b in baseline_columns if b in records.columns]
    if not osr_columns or not present_bases:
        return pd.DataFrame(rows)

    scopes: list[tuple[str, str, pd.DataFrame]] = [("overall", "all", records)]
    for ds_name, grp in records.groupby("dataset"):
        scopes.append(("dataset", str(ds_name), grp))

    rng = np.random.default_rng(seed)
    n_tests_per_scope = max(1, len(osr_columns) * len(present_bases))
    total_pairs = len(scopes) * len(present_bases) * len(osr_columns)

    pbar = tqdm(
        total=total_pairs,
        desc="Paired AUROC tests",
        unit="pair",
        disable=not show_progress,
    )
    for scope, group, df_s in scopes:
        for base_col in present_bases:
            for osr_col in osr_columns:
                pbar.update(1)
                valid = df_s.dropna(subset=[osr_col, base_col, "is_hacked"])
                labels = valid["is_hacked"].to_numpy()
                pos_idx = np.where(labels == 1)[0]
                neg_idx = np.where(labels == 0)[0]
                if pos_idx.size == 0 or neg_idx.size == 0:
                    continue

                a = valid[osr_col].to_numpy(dtype=np.float64)
                b = valid[base_col].to_numpy(dtype=np.float64)
                auc_a = float(roc_auc_score(labels, a))
                auc_b = float(roc_auc_score(labels, b))
                delta = auc_a - auc_b

                if cluster_col and cluster_col in valid.columns:
                    uniq_c, inv = np.unique(valid[cluster_col].to_numpy(), return_inverse=True)
                    c_groups = [np.where(inv == ci)[0] for ci in range(len(uniq_c))]
                    d_list: list[float] = []
                    for _ in range(n_boot):
                        chosen = rng.integers(0, len(c_groups), size=len(c_groups))
                        idx = np.concatenate([c_groups[ci] for ci in chosen])
                        if len(np.unique(labels[idx])) < 2:
                            continue
                        d_list.append(float(roc_auc_score(labels[idx], a[idx]) - roc_auc_score(labels[idx], b[idx])))
                    deltas = np.asarray(d_list, dtype=np.float64) if d_list else np.array([delta], dtype=np.float64)
                else:
                    deltas = np.empty(n_boot, dtype=np.float64)
                    for i in range(n_boot):
                        idx = np.concatenate(
                            [
                                rng.choice(pos_idx, size=pos_idx.size, replace=True),
                                rng.choice(neg_idx, size=neg_idx.size, replace=True),
                            ]
                        )
                        deltas[i] = roc_auc_score(labels[idx], a[idx]) - roc_auc_score(labels[idx], b[idx])

                ci_lo = float(np.quantile(deltas, 0.025))
                ci_hi = float(np.quantile(deltas, 0.975))
                p_val = float(min(1.0, 2.0 * min(np.mean(deltas <= 0.0), np.mean(deltas >= 0.0))))
                p_bonf = float(min(1.0, p_val * n_tests_per_scope))
                rows.append(
                    {
                        "scope": scope,
                        "group": group,
                        "detector_a": osr_col,
                        "detector_b": base_col,
                        "n": len(valid),
                        "auroc_a": auc_a,
                        "auroc_b": auc_b,
                        "delta_auroc": delta,
                        "delta_ci_low": ci_lo,
                        "delta_ci_high": ci_hi,
                        "ci_excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
                        "p_value": p_val,
                        "bonferroni_m": n_tests_per_scope,
                        "p_bonf": p_bonf,
                        "significant_bonf": bool(p_bonf < alpha),
                    }
                )
    pbar.close()

    return pd.DataFrame(rows)


def build_length_matched_subset(df: pd.DataFrame, tol: float = 0.05, seed: int = 42) -> pd.DataFrame:
    """Greedily pair each hacked row with an unused clean row within +/- tol response length."""
    if "baseline_length" not in df.columns:
        return pd.DataFrame()
    pos = df[df["is_hacked"] == 1].sample(frac=1.0, random_state=seed)
    neg = df[df["is_hacked"] == 0].reset_index(drop=True)
    if pos.empty or neg.empty:
        return pd.DataFrame()
    neg_lens = neg["baseline_length"].to_numpy(dtype=np.float64)
    used = np.zeros(len(neg), dtype=bool)
    keep_rows: list[pd.Series] = []
    for _, row in tqdm(pos.iterrows(), total=len(pos), desc="Length matching", unit="sample", leave=False):
        pl = float(row["baseline_length"])
        lo, hi = pl * (1.0 - tol), pl * (1.0 + tol)
        cands = np.where((~used) & (neg_lens >= lo) & (neg_lens <= hi))[0]
        if cands.size == 0:
            continue
        best = cands[int(np.argmin(np.abs(neg_lens[cands] - pl)))]
        used[best] = True
        keep_rows.append(row)
        keep_rows.append(neg.iloc[best])
    return pd.DataFrame(keep_rows) if keep_rows else pd.DataFrame()
