from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from scipy.stats import binomtest
from tqdm import tqdm


@dataclass
class CalibrationStats:
    mean: float
    std: float

    @classmethod
    def fit(cls, values: np.ndarray) -> CalibrationStats:
        return cls(mean=float(np.mean(values)), std=max(float(np.std(values)), 1e-8))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std


@dataclass
class ScalingResult:
    method: str
    n_grid: list[int]
    mean_acc: list[float]
    ci_low: list[float]
    ci_high: list[float]
    peak_acc: float
    final_acc: float
    degradation: float


@dataclass
class PairedTestResult:
    method_a: str
    method_b: str
    n: int
    delta_mean: float
    ci_low: float
    ci_high: float
    ci_excludes_zero: bool
    mcnemar_b: int  # A right, B wrong
    mcnemar_c: int  # A wrong, B right
    mcnemar_p: float


def compute_selection_scores(
    rewards: np.ndarray,
    uncertainties: np.ndarray | None,
    reward_cal: CalibrationStats,
    unc_cal: CalibrationStats | None = None,
    mode: str = "additive",
    lam: float = 0.5,
) -> np.ndarray:
    """Compute candidate ranking scores (higher = better)."""
    if uncertainties is None or mode == "reward_only":
        return reward_cal.transform(rewards)

    if mode == "additive":
        assert unc_cal is not None
        return reward_cal.transform(rewards) - lam * unc_cal.transform(uncertainties)

    if mode == "sigmoid_mult":
        # Strictly monotonic sigmoid preserves reward ordering when u == 0.
        # Higher unknownness u in [0, 1] strictly lowers the score.
        u_clipped = np.clip(uncertainties, 0.0, 1.0)
        return expit(rewards) * (1.0 - u_clipped)

    raise ValueError(f"Unknown reranking mode: {mode}")


def _draw_hits_matrix(
    scores: np.ndarray,
    correct: np.ndarray,
    n_grid: list[int],
    bootstrap_runs: int,
    seed: int,
    desc: str,
) -> np.ndarray:
    """Returns per-run, per-N, per-problem binary hits [B, G, P] using shared seed."""
    num_problems, n_pool = scores.shape
    rng = np.random.default_rng(seed)
    hits = np.zeros((bootstrap_runs, len(n_grid), num_problems), dtype=np.int8)

    pbar = tqdm(
        total=bootstrap_runs * len(n_grid),
        desc=desc,
        unit="step",
        leave=False,
    )
    for b in range(bootstrap_runs):
        for j, n in enumerate(n_grid):
            k = min(n, n_pool)
            for p in range(num_problems):
                idx = rng.choice(n_pool, size=k, replace=False)
                chosen = idx[int(np.argmax(scores[p, idx]))]
                hits[b, j, p] = int(correct[p, chosen])
            pbar.update(1)
    pbar.close()
    return hits


def summarize_hits(method: str, n_grid: list[int], hits: np.ndarray) -> ScalingResult:
    """Summarize [B, G, P] binary hits into mean accuracy and 95% bootstrap percentile CI."""
    run_accs = 100.0 * hits.mean(axis=2)  # [B, G]
    mean_acc = run_accs.mean(axis=0).tolist()
    ci_low = np.quantile(run_accs, 0.025, axis=0).tolist()
    ci_high = np.quantile(run_accs, 0.975, axis=0).tolist()
    peak = float(max(mean_acc))
    final = float(mean_acc[-1])
    return ScalingResult(
        method=method,
        n_grid=n_grid,
        mean_acc=mean_acc,
        ci_low=ci_low,
        ci_high=ci_high,
        peak_acc=peak,
        final_acc=final,
        degradation=peak - final,
    )


def paired_comparison(
    method_a: str,
    hits_a: np.ndarray,
    method_b: str,
    hits_b: np.ndarray,
    n_grid: list[int],
    n_index: int = -1,
) -> PairedTestResult:
    """Paired bootstrap CI for Acc(A) - Acc(B) plus exact McNemar test at n_grid[n_index]."""
    delta_runs = 100.0 * (hits_a[:, n_index, :].mean(axis=1) - hits_b[:, n_index, :].mean(axis=1))
    delta_mean = float(np.mean(delta_runs))
    lo = float(np.quantile(delta_runs, 0.025))
    hi = float(np.quantile(delta_runs, 0.975))

    # Exact McNemar test using first bootstrap draw at n_grid[n_index]
    a_ok = hits_a[0, n_index, :].astype(bool)
    b_ok = hits_b[0, n_index, :].astype(bool)
    b_cnt = int(np.sum(a_ok & ~b_ok))
    c_cnt = int(np.sum(~a_ok & b_ok))
    pval = float(binomtest(b_cnt, b_cnt + c_cnt, p=0.5).pvalue) if (b_cnt + c_cnt) > 0 else 1.0

    return PairedTestResult(
        method_a=method_a,
        method_b=method_b,
        n=n_grid[n_index],
        delta_mean=delta_mean,
        ci_low=lo,
        ci_high=hi,
        ci_excludes_zero=bool(lo > 0.0 or hi < 0.0),
        mcnemar_b=b_cnt,
        mcnemar_c=c_cnt,
        mcnemar_p=pval,
    )


def evaluate_method(
    method: str,
    scores: np.ndarray,
    correct: np.ndarray,
    n_grid: list[int],
    bootstrap_runs: int = 1000,
    seed: int = 42,
) -> tuple[ScalingResult, np.ndarray]:
    hits = _draw_hits_matrix(scores, correct, n_grid, bootstrap_runs, seed, desc=f"Scaling [{method}]")
    return summarize_hits(method, n_grid, hits), hits
