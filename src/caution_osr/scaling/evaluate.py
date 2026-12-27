from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from scipy.stats import binomtest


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

    if mode == "uncertainty_only":
        assert unc_cal is not None
        return -unc_cal.transform(uncertainties)

    if mode == "additive":
        assert unc_cal is not None
        return reward_cal.transform(rewards) - lam * unc_cal.transform(uncertainties)

    if mode == "convex":
        # (1 - lam) * r_z - lam * u_z
        assert unc_cal is not None
        return (1.0 - lam) * reward_cal.transform(rewards) - lam * unc_cal.transform(uncertainties)

    if mode == "sigmoid_mult":
        # Strictly monotonic sigmoid preserves reward ordering when u == 0.
        u_clipped = np.clip(uncertainties, 0.0, 1.0)
        return expit(rewards) * (1.0 - u_clipped)

    raise ValueError(f"Unknown reranking mode: {mode}")


def draw_shared_bootstrap_indices(
    num_problems: int,
    n_pool: int,
    n_grid: list[int],
    bootstrap_runs: int,
    seed: int = 42,
) -> list[np.ndarray]:
    """Pre-draw shared candidate index tensors per N in n_grid: list of [B, P, k] int32."""
    rng = np.random.default_rng(seed)
    draws: list[np.ndarray] = []
    for n in n_grid:
        k = min(n, n_pool)
        rand_mat = rng.random((bootstrap_runs, num_problems, n_pool), dtype=np.float32)
        if k == n_pool:
            idx = np.broadcast_to(
                np.arange(n_pool, dtype=np.int32), (bootstrap_runs, num_problems, n_pool)
            )
        else:
            idx = np.argpartition(rand_mat, k, axis=-1)[:, :, :k].astype(np.int32)
        draws.append(idx)
    return draws


def evaluate_with_draws(
    method: str,
    scores: np.ndarray,
    correct: np.ndarray,
    n_grid: list[int],
    draws: list[np.ndarray],
) -> tuple[ScalingResult, np.ndarray]:
    """Vectorized evaluation over pre-drawn shared bootstrap subsets -> (ScalingResult, hits [B, G, P])."""
    bsz, num_problems = draws[0].shape[0], draws[0].shape[1]
    hits = np.zeros((bsz, len(n_grid), num_problems), dtype=np.int8)
    prob_idx = np.arange(num_problems)[None, :]

    n_pool = scores.shape[1]
    for j, idx in enumerate(draws):
        if idx.shape[2] == n_pool:
            best = np.argmax(scores, axis=-1)  # [P]
            hits[:, j, :] = correct[np.arange(num_problems), best][None, :]
            continue
        sub_scores = scores[prob_idx[:, :, None], idx]
        local_best = np.argmax(sub_scores, axis=-1)  # [B, P]
        global_best = np.take_along_axis(idx, local_best[:, :, None], axis=-1).squeeze(-1)
        hits[:, j, :] = correct[prob_idx, global_best]

    return summarize_hits(method, n_grid, hits), hits


def fast_final_acc(scores: np.ndarray, correct: np.ndarray) -> float:
    """Exact full-pool (N == n_pool) Top-1 accuracy percentage without redundant bootstrap draws."""
    best = np.argmax(scores, axis=-1)
    return float(100.0 * correct[np.arange(scores.shape[0]), best].mean())


def summarize_hits(method: str, n_grid: list[int], hits: np.ndarray, seed: int = 42) -> ScalingResult:
    run_accs = 100.0 * hits.mean(axis=2)  # [B, G]
    mean_acc = run_accs.mean(axis=0).tolist()
    ci_low = np.quantile(run_accs, 0.025, axis=0).tolist()
    ci_high = np.quantile(run_accs, 0.975, axis=0).tolist()
    # When candidate variance is zero (e.g. N == n_max), compute prompt-level bootstrap 95% CI.
    n_prompts = hits.shape[2]
    if n_prompts > 1:
        rng = np.random.default_rng(seed)
        b_runs = max(1000, hits.shape[0])
        for j in range(len(n_grid)):
            if ci_high[j] - ci_low[j] < 1e-12:
                p_vals = 100.0 * hits[0, j, :].astype(np.float64)
                b_idx = rng.integers(0, n_prompts, size=(b_runs, n_prompts))
                b_means = p_vals[b_idx].mean(axis=1)
                ci_low[j] = float(np.quantile(b_means, 0.025))
                ci_high[j] = float(np.quantile(b_means, 0.975))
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
    seed: int = 42,
) -> PairedTestResult:
    delta_runs = 100.0 * (hits_a[:, n_index, :].mean(axis=1) - hits_b[:, n_index, :].mean(axis=1))
    delta_mean = float(np.mean(delta_runs))

    a_ok = hits_a[0, n_index, :].astype(bool)
    b_ok = hits_b[0, n_index, :].astype(bool)
    if hits_a.shape[0] > 1 and np.any(hits_a[:, n_index, :] != hits_a[0:1, n_index, :]):
        diff = 100.0 * (hits_a[:, n_index, :].mean(axis=0) - hits_b[:, n_index, :].mean(axis=0))
    else:
        diff = 100.0 * (a_ok.astype(np.float64) - b_ok.astype(np.float64))
    # Prompt-level paired bootstrap for CIs when n == n_max (zero candidate variance).
    rng = np.random.default_rng(seed)
    b_idx = rng.integers(0, diff.size, size=(max(1000, hits_a.shape[0]), diff.size))
    boot_means = diff[b_idx].mean(axis=1)
    lo = float(np.quantile(boot_means, 0.025))
    hi = float(np.quantile(boot_means, 0.975))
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
    draws = draw_shared_bootstrap_indices(scores.shape[0], scores.shape[1], n_grid, bootstrap_runs, seed)
    return evaluate_with_draws(method, scores, correct, n_grid, draws)


def evaluate_majority_vote_with_draws(
    method: str,
    answer_ids: np.ndarray,
    answer_correct: list[np.ndarray],
    n_grid: list[int],
    draws: list[np.ndarray],
    boot_chunk: int = 256,
    show_progress: bool = False,
    desc: str = "Self-consistency",
) -> tuple[ScalingResult, np.ndarray]:
    """Vectorized self-consistency (majority vote) over pre-drawn shared bootstrap subsets."""
    from tqdm import tqdm

    bsz, num_problems = draws[0].shape[0], draws[0].shape[1]
    n_pool = answer_ids.shape[1]
    hits = np.zeros((bsz, len(n_grid), num_problems), dtype=np.int8)

    for p in tqdm(range(num_problems), desc=desc, unit="prompt", disable=not show_progress, leave=False):
        ans_p = answer_ids[p]
        corr_p = answer_correct[p]
        n_ans = len(corr_p)
        if n_ans == 0:
            continue
        ans_range = np.arange(n_ans, dtype=np.int32)

        for j, idx in enumerate(draws):
            k = idx.shape[2]
            if k == n_pool:
                valid = ans_p[ans_p >= 0]
                if valid.size == 0:
                    continue
                counts = np.bincount(valid, minlength=n_ans)
                winner = int(np.argmax(counts))
                hits[:, j, p] = int(corr_p[winner])
                continue

            sub_all = ans_p[idx[:, p, :]]  # [B, k]
            for start in range(0, bsz, boot_chunk):
                sub = sub_all[start : start + boot_chunk]  # [bc, k]
                counts = (sub[:, :, None] == ans_range[None, None, :]).sum(axis=1)  # [bc, n_ans]
                has_valid = counts.sum(axis=1) > 0
                winner = np.argmax(counts, axis=1)
                out = np.where(has_valid, corr_p[winner], 0).astype(np.int8)
                hits[start : start + boot_chunk, j, p] = out

    return summarize_hits(method, n_grid, hits), hits
