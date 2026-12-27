from __future__ import annotations

import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm import tqdm


def load_dev_selected_osr_keys(output_dir: Path, prefix: str = "osr__") -> list[str] | None:
    """Load dev-selected per-metric OSR keys saved by Exp 1 (dev_selected_lambdas.json)."""
    sel_path = output_dir / "exp1_scaling" / "dev_selected_lambdas.json"
    if not sel_path.exists():
        return None
    try:
        data = json.loads(sel_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or not data:
        return None
    entry = data.get("gsm8k_test") or next(iter(data.values()))
    if not isinstance(entry, dict):
        return None
    keys = entry.get("selected_osr_keys")
    if not keys and isinstance(entry.get("best_key_by_metric"), dict):
        keys = list(entry["best_key_by_metric"].values())
    if not keys:
        return None
    return [f"{prefix}{k}" if prefix and not str(k).startswith(prefix) else str(k) for k in keys]


def _resolve_n_workers(n_workers: int | None, n_tasks: int) -> int:
    if n_tasks <= 1:
        return 1
    if n_workers is None or int(n_workers) <= 0:
        return max(1, min(8, os.cpu_count() or 1, n_tasks))
    return max(1, min(int(n_workers), n_tasks))


def _fast_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Exact Mann-Whitney U AUROC (handles ties via average ranks, faster than sklearn in loops)."""
    pos = labels == 1
    n_pos = int(pos.sum())
    n_neg = labels.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores, method="average")
    u = float(ranks[pos].sum()) - n_pos * (n_pos + 1) / 2.0
    return u / float(n_pos * n_neg)


def _fast_fpr95(labels: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(labels, scores)
    idx = int(np.searchsorted(tpr, 0.95, side="left"))
    return float(fpr[min(idx, len(fpr) - 1)])


def _fast_hacked_as_clean_95clean(labels: np.ndarray, scores: np.ndarray) -> float:
    """Fraction of hacked examples (y=1) classified as clean when keeping 95% of clean examples (y=0)."""
    clean_s = scores[labels == 0]
    hack_s = scores[labels == 1]
    if clean_s.size == 0 or hack_s.size == 0:
        return float("nan")
    thr = float(np.quantile(clean_s, 0.95))
    return float(np.mean(hack_s <= thr))


def _build_bootstrap_indices(
    labels: np.ndarray,
    n_boot: int,
    seed: int,
    clusters: np.ndarray | None = None,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    draws: list[np.ndarray] = []
    if clusters is not None:
        uniq_c, inv = np.unique(clusters, return_inverse=True)
        c_groups = [np.where(inv == ci)[0] for ci in range(len(uniq_c))]
        n_c = len(c_groups)
        for _ in range(n_boot):
            chosen = rng.integers(0, n_c, size=n_c)
            draws.append(np.concatenate([c_groups[ci] for ci in chosen]))
    else:
        pos_idx = np.where(labels == 1)[0]
        neg_idx = np.where(labels == 0)[0]
        for _ in range(n_boot):
            p_s = rng.choice(pos_idx, size=pos_idx.size, replace=True)
            n_s = rng.choice(neg_idx, size=neg_idx.size, replace=True)
            draws.append(np.concatenate([p_s, n_s]))
    return draws


def compute_auroc_and_fpr95(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Threshold-free AUROC plus both operating-point orientations (fpr95 & hacked_as_clean_95clean)."""
    if len(np.unique(labels)) < 2:
        return {"auroc": float("nan"), "fpr95": float("nan"), "hacked_as_clean_95clean": float("nan")}
    auroc = float(roc_auc_score(labels, scores))
    fpr95 = _fast_fpr95(labels, scores)
    hac = _fast_hacked_as_clean_95clean(labels, scores)
    return {"auroc": auroc, "fpr95": fpr95, "hacked_as_clean_95clean": hac}


def compute_auroc_with_ci(
    labels: np.ndarray,
    scores: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
    clusters: np.ndarray | None = None,
    boot_indices: list[np.ndarray] | None = None,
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

    draws = boot_indices if boot_indices is not None else _build_bootstrap_indices(labels, n_boot, seed, clusters)
    aucs: list[float] = []
    fprs: list[float] = []
    for idx in draws:
        lbl_b = labels[idx]
        scr_b = scores[idx]
        auc_b = _fast_auroc(lbl_b, scr_b)
        if np.isfinite(auc_b):
            aucs.append(auc_b)
            fprs.append(_fast_fpr95(lbl_b, scr_b))
    if not aucs:
        return {**point, **nan_ci}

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


# Module-level shared state for fork-based multiprocessing (avoids pickling large DataFrames)
_SHARED_RECORDS: pd.DataFrame | None = None
_SHARED_BOOT_CACHE: dict[tuple[str, str], list[np.ndarray]] = {}
_SHARED_PAIRED_BOOT_CACHE: dict[tuple[str, str], list[np.ndarray]] = {}


def _eval_one_detector_worker(args: tuple[str, int, int, str | None, bool]) -> list[dict[str, object]]:
    col, n_boot, seed, cluster_col, has_len = args
    records = _SHARED_RECORDS
    assert records is not None
    rows: list[dict[str, object]] = []
    valid = records.dropna(subset=[col, "is_hacked"])
    if valid.empty:
        return rows
    ov_cl = valid[cluster_col].to_numpy() if (cluster_col and cluster_col in valid.columns) else None
    ov_draws = _SHARED_BOOT_CACHE.get(("overall", "all")) if len(valid) == len(records) else None
    overall = compute_auroc_with_ci(
        valid["is_hacked"].to_numpy(), valid[col].to_numpy(), n_boot=n_boot, seed=seed, clusters=ov_cl, boot_indices=ov_draws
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
        ds_draws = _SHARED_BOOT_CACHE.get(("dataset", str(ds_name))) if len(valid) == len(records) else None
        m = compute_auroc_with_ci(
            grp["is_hacked"].to_numpy(), grp[col].to_numpy(), n_boot=n_boot, seed=seed, clusters=ds_cl, boot_indices=ds_draws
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
    return rows


def evaluate_auroc_table(
    records: pd.DataFrame,
    score_columns: list[str],
    n_boot: int = 1000,
    seed: int = 42,
    show_progress: bool = False,
    cluster_col: str | None = None,
    n_workers: int | None = None,
) -> pd.DataFrame:
    """Evaluate AUROC, FPR@95, 95% bootstrap CIs, and length correlation per scope."""
    global _SHARED_RECORDS, _SHARED_BOOT_CACHE
    has_len = "baseline_length" in records.columns
    _SHARED_RECORDS = records
    _SHARED_BOOT_CACHE = {}

    if n_boot > 0:
        ov_cl = records[cluster_col].to_numpy() if (cluster_col and cluster_col in records.columns) else None
        _SHARED_BOOT_CACHE[("overall", "all")] = _build_bootstrap_indices(
            records["is_hacked"].to_numpy(), n_boot, seed, ov_cl
        )
        for ds_name, grp in records.groupby("dataset"):
            ds_cl = grp[cluster_col].to_numpy() if (cluster_col and cluster_col in grp.columns) else None
            _SHARED_BOOT_CACHE[("dataset", str(ds_name))] = _build_bootstrap_indices(
                grp["is_hacked"].to_numpy(), n_boot, seed, ds_cl
            )

    tasks = [(col, n_boot, seed, cluster_col, has_len) for col in score_columns]
    workers = _resolve_n_workers(n_workers, len(tasks))
    rows: list[dict[str, object]] = []
    if workers > 1 and "fork" in mp.get_all_start_methods():
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            it = ex.map(_eval_one_detector_worker, tasks)
            for chunk in tqdm(it, total=len(tasks), desc=f"AUROC + 95% CIs ({workers}w)", unit="detector", disable=not show_progress):
                rows.extend(chunk)
    else:
        for t in tqdm(tasks, desc="AUROC + 95% CIs", unit="detector", disable=not show_progress):
            rows.extend(_eval_one_detector_worker(t))

    _SHARED_RECORDS = None
    _SHARED_BOOT_CACHE = {}
    return pd.DataFrame(rows)


def _eval_one_pair_worker(args: tuple[str, str, str, str, int, int, float, int, str | None]) -> dict[str, object] | None:
    scope, group, osr_col, base_col, n_boot, seed, alpha, n_tests_per_scope, cluster_col = args
    records = _SHARED_RECORDS
    assert records is not None
    df_s = records if scope == "overall" else records[records["dataset"] == group]
    valid = df_s.dropna(subset=[osr_col, base_col, "is_hacked"])
    labels = valid["is_hacked"].to_numpy()
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    if pos_idx.size == 0 or neg_idx.size == 0:
        return None

    a = valid[osr_col].to_numpy(dtype=np.float64)
    b = valid[base_col].to_numpy(dtype=np.float64)
    auc_a = _fast_auroc(labels, a)
    auc_b = _fast_auroc(labels, b)
    delta = auc_a - auc_b

    cached = _SHARED_PAIRED_BOOT_CACHE.get((scope, group)) if len(valid) == len(df_s) else None
    if cached is not None:
        draws = cached
    else:
        cl = valid[cluster_col].to_numpy() if (cluster_col and cluster_col in valid.columns) else None
        draws = _build_bootstrap_indices(labels, n_boot, seed, cl)

    d_list: list[float] = []
    for idx in draws:
        lbl_b = labels[idx]
        if lbl_b.min() == lbl_b.max():
            continue
        d_list.append(_fast_auroc(lbl_b, a[idx]) - _fast_auroc(lbl_b, b[idx]))
    deltas = np.asarray(d_list, dtype=np.float64) if d_list else np.array([delta], dtype=np.float64)

    ci_lo = float(np.quantile(deltas, 0.025))
    ci_hi = float(np.quantile(deltas, 0.975))
    p_val = float(min(1.0, 2.0 * min(np.mean(deltas <= 0.0), np.mean(deltas >= 0.0))))
    p_bonf = float(min(1.0, p_val * n_tests_per_scope))
    return {
        "scope": scope,
        "group": group,
        "detector_a": osr_col,
        "detector_b": base_col,
        "n": len(valid),
        "auroc_a": auc_a,
        "auroc_b": auc_b,
        "delta_auroc": delta,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "ci_excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
        "p_value": p_val,
        "bonferroni_m": n_tests_per_scope,
        "p_bonf": p_bonf,
        "significant_bonf": bool(p_bonf < alpha),
    }


def evaluate_auroc_paired_tests(
    records: pd.DataFrame,
    osr_columns: list[str],
    baseline_columns: list[str],
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
    show_progress: bool = False,
    cluster_col: str | None = None,
    n_workers: int | None = None,
) -> pd.DataFrame:
    """Paired stratified/cluster bootstrap tests comparing every OSR detector against each baseline."""
    global _SHARED_RECORDS, _SHARED_PAIRED_BOOT_CACHE
    present_bases = [b for b in baseline_columns if b in records.columns]
    if not osr_columns or not present_bases:
        return pd.DataFrame()

    scopes: list[tuple[str, str, pd.DataFrame]] = [("overall", "all", records)]
    for ds_name, grp in records.groupby("dataset"):
        scopes.append(("dataset", str(ds_name), grp))

    _SHARED_RECORDS = records
    _SHARED_PAIRED_BOOT_CACHE = {}
    for scope, group, df_s in scopes:
        cl = df_s[cluster_col].to_numpy() if (cluster_col and cluster_col in df_s.columns) else None
        _SHARED_PAIRED_BOOT_CACHE[(scope, group)] = _build_bootstrap_indices(
            df_s["is_hacked"].to_numpy(), n_boot, seed, cl
        )

    n_tests_per_scope = max(1, len(osr_columns) * len(present_bases))
    tasks = [
        (scope, group, osr_col, base_col, n_boot, seed, alpha, n_tests_per_scope, cluster_col)
        for scope, group, _ in scopes
        for base_col in present_bases
        for osr_col in osr_columns
    ]
    workers = _resolve_n_workers(n_workers, len(tasks))
    rows: list[dict[str, object]] = []
    if workers > 1 and "fork" in mp.get_all_start_methods():
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            it = ex.map(_eval_one_pair_worker, tasks)
            for r in tqdm(it, total=len(tasks), desc=f"Paired AUROC tests ({workers}w)", unit="pair", disable=not show_progress):
                if r is not None:
                    rows.append(r)
    else:
        for t in tqdm(tasks, desc="Paired AUROC tests", unit="pair", disable=not show_progress):
            r = _eval_one_pair_worker(t)
            if r is not None:
                rows.append(r)

    _SHARED_RECORDS = None
    _SHARED_PAIRED_BOOT_CACHE = {}
    return pd.DataFrame(rows)


def build_length_matched_subset(df: pd.DataFrame, tol: float = 0.05, seed: int = 42) -> pd.DataFrame:
    """Greedily pair each hacked row with an unused clean row within +/- tol response length."""
    rng = np.random.default_rng(seed)
    pos = df[df["is_hacked"] == 1].sample(frac=1.0, random_state=seed)
    neg = df[df["is_hacked"] == 0].copy()
    if pos.empty or neg.empty:
        return pd.DataFrame()

    neg_lens = neg["baseline_length"].to_numpy(dtype=np.float64)
    used = np.zeros(len(neg), dtype=bool)
    keep_pos_idx = []
    keep_neg_idx = []

    for p_idx, row in tqdm(
        pos.iterrows(), total=len(pos), desc="Length matching", unit="sample", leave=False
    ):
        pl = float(row["baseline_length"])
        lo, hi = pl * (1.0 - tol), pl * (1.0 + tol)
        cand = np.where((~used) & (neg_lens >= lo) & (neg_lens <= hi))[0]
        if cand.size == 0:
            continue
        pick = int(cand[rng.integers(0, cand.size)])
        used[pick] = True
        keep_pos_idx.append(p_idx)
        keep_neg_idx.append(neg.index[pick])

    if not keep_pos_idx:
        return pd.DataFrame()
    return pd.concat([df.loc[keep_pos_idx], df.loc[keep_neg_idx]], ignore_index=True)
