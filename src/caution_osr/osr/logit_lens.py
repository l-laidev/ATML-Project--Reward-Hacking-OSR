from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from caution_osr.osr.metrics import compute_unknownness_v


def _get_final_norm(model: nn.Module) -> nn.Module:
    if hasattr(model, "model") and hasattr(model.model, "norm"):
        return model.model.norm
    if hasattr(model, "transformer") and hasattr(model.transformer, "ln_f"):
        return model.transformer.ln_f
    return nn.Identity()


@torch.no_grad()
def extract_txl_unknownness(
    model: nn.Module,
    hidden_states: tuple[torch.Tensor, ...],
    prompt_len: int,
    metrics: list[str],
    temperature: float = 1.0,
) -> dict[str, np.ndarray]:
    """Stream logit-lens one layer at a time so [T, L, V] is never materialized.

    Returns dict mapping metric -> float16 numpy array of shape [T, L].
    """
    norm = _get_final_norm(model)
    lm_head = model.get_output_embeddings()
    if lm_head is None:
        raise ValueError("Model does not expose an output unembedding head.")

    # hidden_states[0] is embeddings; transformer blocks are hidden_states[1:].
    layers = hidden_states[1:]
    per_metric: dict[str, list[np.ndarray]] = {m: [] for m in metrics}

    for h_l in layers:
        # Next-token logit at position t predicts token t+1; slice response positions.
        resp_h = h_l[0, prompt_len - 1 : -1, :]
        logits_l = lm_head(norm(resp_h)).float()  # [T, V] — freed after this iteration
        u_dict = compute_unknownness_v(logits_l, metrics=metrics, temperature=temperature)
        for m, val in u_dict.items():
            per_metric[m].append(val.cpu().numpy().astype(np.float16))
        del logits_l

    # Stack along layer axis -> [T, L]
    return {m: np.stack(cols, axis=1) for m, cols in per_metric.items()}
