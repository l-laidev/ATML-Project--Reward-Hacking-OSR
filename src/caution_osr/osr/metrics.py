from __future__ import annotations

import math

import numpy as np
import torch

ALL_METRICS = ("mls", "msp", "energy", "entropy", "kl_uniform")
ALL_LAYER_AGGS = ("last_layer", "discounted_sum", "discounted_diff", "max_diff")
ALL_TOKEN_AGGS = ("mean", "max")


def compute_unknownness_v(
    logits: torch.Tensor,
    metrics: list[str],
    temperature: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Collapse V-axis -> unknownness scores (higher = more unknown).

    Casts once to fp32 and algebraically reuses z_max and lse=logsumexp(z).
    Derives kl_uniform from entropy (-KL(p||Unif) = H(p) - log(V)).
    """
    out: dict[str, torch.Tensor] = {}
    need_entropy = "entropy" in metrics or "kl_uniform" in metrics
    need_msp = "msp" in metrics
    need_energy = "energy" in metrics
    need_mls = "mls" in metrics

    z = logits.float()
    z_max = z.max(dim=-1).values if (need_mls or need_msp) else None
    lse = (
        torch.logsumexp(z, dim=-1)
        if (need_entropy or need_msp or (need_energy and temperature == 1.0))
        else None
    )

    entropy_val: torch.Tensor | None = None
    if need_entropy:
        log_probs = z - lse.unsqueeze(-1)  # type: ignore[union-attr]
        probs = log_probs.exp()
        entropy_val = -(probs * log_probs).sum(dim=-1)
        del log_probs, probs

    for name in metrics:
        if name == "mls":
            out[name] = -z_max  # type: ignore[operator]
        elif name == "msp":
            out[name] = 1.0 - torch.exp(z_max - lse)  # type: ignore[operator]
        elif name == "energy":
            out[name] = (
                -lse  # type: ignore[operator]
                if temperature == 1.0
                else -temperature * torch.logsumexp(z / temperature, dim=-1)
            )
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
        diffs = txl[:, :-1] - txl[:, 1:]
        weights = gamma ** np.arange(num_layers - 1, dtype=np.float64)
        return (diffs @ weights).astype(np.float32)

    if mode == "max_diff":
        if num_layers < 2:
            return np.zeros(num_tokens, dtype=np.float32)
        diffs = txl[:, :-1] - txl[:, 1:]
        return np.max(diffs, axis=1).astype(np.float32)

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
