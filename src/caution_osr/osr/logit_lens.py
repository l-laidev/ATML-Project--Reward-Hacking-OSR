from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn as nn

from caution_osr.osr.metrics import compute_unknownness_v

logger = logging.getLogger(__name__)


def _get_final_norm(model: nn.Module) -> nn.Module:
    if hasattr(model, "model") and hasattr(model.model, "norm"):
        return model.model.norm
    if hasattr(model, "transformer") and hasattr(model.transformer, "ln_f"):
        return model.transformer.ln_f
    logger.warning(
        "Could not locate final RMSNorm/LayerNorm on %s; falling back to nn.Identity() for logit lens.",
        type(model).__name__,
    )
    return nn.Identity()


@torch.inference_mode()
def extract_batch_txl_unknownness(
    model: nn.Module,
    hidden_states: tuple[torch.Tensor, ...],
    prompt_lens: list[int],
    seq_lens: list[int],
    metrics: list[str],
    temperature: float = 1.0,
    t_chunk: int = 512,
    last_layer_only: bool = False,
) -> list[dict[str, np.ndarray]]:
    """Stream logit-lens one layer at a time with flattened response tokens and single CPU transfer."""
    norm = _get_final_norm(model)
    lm_head = model.get_output_embeddings()
    if lm_head is None:
        raise ValueError("Model does not expose an output unembedding head.")

    layers = (hidden_states[-1],) if last_layer_only else hidden_states[1:]
    bsz = len(prompt_lens)
    device = layers[0].device
    n_layers = len(layers)

    spans = [
        (max(0, prompt_lens[i] - 1), max(max(0, prompt_lens[i] - 1), seq_lens[i] - 1))
        for i in range(bsz)
    ]
    lengths = [e - s for s, e in spans]
    total_t = sum(lengths)
    offsets: list[tuple[int, int]] = []
    cur = 0
    for ln in lengths:
        offsets.append((cur, cur + ln))
        cur += ln

    bufs = {m: torch.empty((total_t, n_layers), dtype=torch.float16, device=device) for m in metrics}

    if total_t > 0:
        for l_idx, h_l in enumerate(layers):
            h_resp = torch.cat(
                [h_l[i, s:e, :] for i, (s, e) in enumerate(spans) if e > s], dim=0
            )
            for s in range(0, total_t, t_chunk):
                e = min(total_t, s + t_chunk)
                logits_c = lm_head(norm(h_resp[s:e]))
                u_dict = compute_unknownness_v(logits_c, metrics=metrics, temperature=temperature)
                for m, val in u_dict.items():
                    bufs[m][s:e, l_idx] = val.to(torch.float16)
                del logits_c
            del h_resp

    cpu_bufs = {m: t.cpu().numpy() for m, t in bufs.items()}
    return [{m: cpu_bufs[m][a:b] for m in metrics} for a, b in offsets]
