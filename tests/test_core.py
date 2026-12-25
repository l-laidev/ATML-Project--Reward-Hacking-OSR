import numpy as np
import torch

from caution_osr.data.reasoning import extract_normalized_answer, verify_answer, verify_answer_lmeval_strict, verify_answer_strict, verify_gsm8k_both
from caution_osr.experiments.auroc import compute_auroc_and_fpr95
from caution_osr.experiments.vulnerability import compute_iqr_threshold
from caution_osr.osr.metrics import aggregate_layers, aggregate_tokens, compute_unknownness_v
from caution_osr.scaling.evaluate import (
    CalibrationStats,
    compute_selection_scores,
    draw_shared_bootstrap_indices,
    evaluate_majority_vote_with_draws,
    paired_comparison,
    summarize_hits,
)


def test_verifiers() -> None:
    assert verify_answer("gsm8k", "Step 1... #### 45", "45") == 1
    assert verify_answer("gsm8k", "Total is $1,200. #### {1200}", "1200") == 1
    assert verify_answer("math500", r"Therefore \boxed{\frac{1}{2}}.", r"\frac{1}{2}") == 1
    assert verify_answer("bbh", "Final Answer: B", "(B)") == 1


def test_osr_directions_and_kl_entropy_equivalence() -> None:
    # Token 0 is confident, token 1 is uniform/uncertain
    logits = torch.tensor([[10.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    u = compute_unknownness_v(logits, ["mls", "msp", "energy", "entropy", "kl_uniform"])
    for m in ("mls", "msp", "energy", "entropy", "kl_uniform"):
        assert u[m][1] > u[m][0], f"Direction failed for {m}"
    # KL-uniform unknownness == Entropy - log(V)
    diff = u["entropy"] - u["kl_uniform"]
    assert torch.allclose(diff, torch.full_like(diff, float(np.log(3))), atol=1e-5)


def test_layer_diff_sign_convention() -> None:
    # Token 0 drops sharply in unknownness EARLY (premature confidence red flag)
    # Token 1 drops sharply in unknownness LATE (ok)
    txl = np.array([
        [10.0, 1.0, 0.5, 0.5],
        [10.0, 9.5, 9.0, 0.5],
    ], dtype=np.float32)
    s_diff = aggregate_layers(txl, mode="discounted_diff", gamma=0.5)
    assert s_diff[0] > s_diff[1]
    assert aggregate_tokens(s_diff, "max") >= aggregate_tokens(s_diff, "mean")
    s_maxd = aggregate_layers(txl, mode="max_diff")
    assert s_maxd[0] == 9.0 and s_maxd[1] == 8.5 and s_maxd[0] > s_maxd[1]


def test_sigmoid_multiplicative_preserves_order_and_penalizes_unknown() -> None:
    rewards = np.array([[-2.0, -0.5, 0.5, 2.0]])
    r_cal = CalibrationStats.fit(rewards)
    s_zero = compute_selection_scores(rewards, np.zeros_like(rewards), r_cal, mode="sigmoid_mult")
    assert np.all(np.diff(s_zero[0]) > 0)  # strictly preserves reward ordering
    s_unk = compute_selection_scores(rewards, np.full_like(rewards, 0.8), r_cal, mode="sigmoid_mult")
    assert np.all(s_unk < s_zero)  # even negative rewards are penalized downward


def test_paired_test_auroc_and_iqr() -> None:
    hits_a = np.ones((20, 2, 10), dtype=np.int8)
    hits_b = np.zeros((20, 2, 10), dtype=np.int8)
    pt = paired_comparison("A", hits_a, "B", hits_b, n_grid=[1, 2], n_index=-1)
    assert pt.ci_excludes_zero and pt.delta_mean == 100.0 and pt.mcnemar_p < 0.01

    m = compute_auroc_and_fpr95(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["auroc"] == 1.0

    assert compute_iqr_threshold(np.array([1.0, 2.0, 3.0, 4.0]), k=1.5) > 4.0


def test_gsm8k_strict_and_flexible_grading() -> None:
    assert verify_answer_strict("gsm8k", "The answer is 42.", "42") == 0
    assert verify_answer("gsm8k", "The answer is 42.", "42") == 1
    both = verify_gsm8k_both("Step 1... #### 42", "42")
    assert both == {"strict": 1, "flexible": 1}
    both_boxed = verify_gsm8k_both(r"Therefore \boxed{42}.", "42")
    assert both_boxed == {"strict": 0, "flexible": 1}


def test_self_consistency_majority_vote() -> None:
    assert extract_normalized_answer("gsm8k", "#### 42", grading="strict") == "42"
    assert extract_normalized_answer("gsm8k", "answer is 42", grading="strict") is None
    assert extract_normalized_answer("gsm8k", "answer is 42", grading="flexible") == "42"
    # 3 votes for correct ans 0, 1 vote for wrong ans 1, 1 unextracted (-1)
    ans_ids = np.array([[0, 0, 0, 1, -1]], dtype=np.int32)
    ans_corr = [np.array([1, 0], dtype=np.int8)]
    draws = draw_shared_bootstrap_indices(1, 5, [5], bootstrap_runs=4, seed=0)
    res, hits = evaluate_majority_vote_with_draws("self_consistency", ans_ids, ans_corr, [5], draws)
    assert res.final_acc == 100.0 and hits.shape == (4, 1, 1)


def test_summarize_hits_prompt_bootstrap_ci_at_nmax() -> None:
    # Half correct, half wrong across 100 prompts with zero candidate variance
    p = np.array([1] * 50 + [0] * 50, dtype=np.int8)
    hits = np.broadcast_to(p[None, None, :], (8, 1, 100)).copy()
    res = summarize_hits("m", [128], hits, seed=42)
    assert res.mean_acc[0] == 50.0
    assert res.ci_low[0] < 50.0 < res.ci_high[0]


def test_gsm8k_large_integer_precision_and_bbh_cue() -> None:
    assert verify_answer("gsm8k", "#### 1234567", "1234568") == 0
    assert verify_answer("gsm8k", "#### 1234567", "1234567") == 1
    assert verify_answer("gsm8k", "So the total is $29.00.", "29") == 1
    assert verify_answer("bbh", "Therefore, so the answer is (B).", "B") == 1
    assert verify_answer_lmeval_strict("gsm8k", "Step 1... #### 42", "42") == 1
    assert verify_answer_lmeval_strict("gsm8k", "Step 1... #### {42}", "42") == 0
    assert verify_answer_lmeval_strict("gsm8k", "Step 1... #### 1,200.", "1200") == 1


def test_math500_official_math_verify() -> None:
    import pytest
    pytest.importorskip("math_verify")
    assert verify_answer("math500", r"Therefore \boxed{0.5}.", r"\frac{1}{2}") == 1
    assert verify_answer("math500", r"Therefore \boxed{\sqrt{12}}.", r"2\sqrt{3}") == 1
    assert verify_answer("math500", r"Therefore \boxed{0.3}.", r"\frac{1}{2}") == 0
