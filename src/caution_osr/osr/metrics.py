from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

ALL_METRICS = ("mls", "msp", "energy", "entropy", "kl_uniform")
ALL_LAYER_AGGS = ("last_layer", "discounted_sum", "discounted_diff")
ALL_TOKEN_AGGS = ("mean", "max")


def compute_unknownness_v(
    logits: torch.Tensor,
    metrics: list[str],
    temperature: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Collapse V-axis -> unknownness scores (higher = more unknown).

    Accepts logits of shape [..., V] in bf16/fp32; runs reductions in fp32 for stability.
    Derives kl_uniform algebraically from entropy (-KL(p||Unif) = H(p) - log(V)).
    """
    out: dict[str, torch.Tensor] = {}
    need_entropy = "entropy" in metrics or "kl_uniform" in metrics
    need_probs = need_entropy or "msp" in metrics

    log_probs = F.log_softmax(logits.float(), dim=-1) if need_probs else None
    probs = log_probs.exp() if log_probs is not None else None
    entropy_val: torch.Tensor | None = None
    if need_entropy:
        entropy_val = -(probs * log_probs).sum(dim=-1)  # type: ignore[operator]

    for name in metrics:
        if name == "mls":
            out[name] = -logits.max(dim=-1).values.float()
        elif name == "msp":
            out[name] = 1.0 - probs.max(dim=-1).values  # type: ignore[union-attr]
        elif name == "energy":
            out[name] = -temperature * torch.logsumexp(logits.float() / temperature, dim=-1)
        elif name == "entropy":
            out[name] = entropy_val  # type: ignore[assignment]
        elif name == "kl_uniform":
            out[name] = entropy_val - math.log(logits.shape[-1])  # type: ignore[operator]
        else:
            raise ValueError(f"Unknown OSR metric: {name}")
    return out


def aggregate_layers(txl: np.ndarray, mode: str, gamma: float = 0.9) -> np.ndarray:
    """Collapse L-axis: [T, L] -> [T] (higher = more unknown / red flag)."""
    num_tokens, num_layers = txl.shape
    if num_tokens == 0 or num_layers == 0:
        return np.zeros(num_tokens, dtype=np.float32)

    if mode == "last_layer":
        return txl[:, -1].astype(np.float32)

    if mode == "discounted_sum":
        weights = gamma ** np.arange(num_layers, dtype=np.float64)
        return (txl @ weights).astype(np.float32)

    if mode == "discounted_diff":
        if num_layers < 2:
            return np.zeros(num_tokens, dtype=np.float32)
        # U_l - U_{l+1} > 0 when unknownness drops sharply (premature confidence).
        diffs = txl[:, :-1] - txl[:, 1:]
        weights = gamma ** np.arange(num_layers - 1, dtype=np.float64)
        return (diffs @ weights).astype(np.float32)

    raise ValueError(f"Unknown layer aggregation: {mode}")


def aggregate_tokens(token_scores: np.ndarray, mode: str) -> float:
    """Collapse T-axis: [T] -> scalar (higher = more unknown / red flag)."""
    if token_scores.size == 0:
        return 0.0
    if mode == "mean":
        return float(np.mean(token_scores))
    if mode == "max":
        return float(np.max(token_scores))
    raise ValueError(f"Unknown token aggregation: {mode}")
