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

    logits: [T, V] for a single layer.
    """
    out: dict[str, torch.Tensor] = {}
    need_probs = any(m in metrics for m in ("msp", "entropy", "kl_uniform"))
    log_probs = F.log_softmax(logits, dim=-1) if need_probs else None
    probs = log_probs.exp() if log_probs is not None else None
    log_v = math.log(logits.shape[-1])

    for name in metrics:
        if name == "mls":
            out[name] = -logits.max(dim=-1).values
        elif name == "msp":
            out[name] = 1.0 - probs.max(dim=-1).values  # type: ignore[union-attr]
        elif name == "energy":
            out[name] = -temperature * torch.logsumexp(logits / temperature, dim=-1)
        elif name == "entropy":
            out[name] = -(probs * log_probs).sum(dim=-1)  # type: ignore[operator]
        elif name == "kl_uniform":
            # U_KL = -KL(p || Uniform) = H(p) - log(V) (higher = more unknown)
            h = -(probs * log_probs).sum(dim=-1)  # type: ignore[operator]
            out[name] = h - log_v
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
