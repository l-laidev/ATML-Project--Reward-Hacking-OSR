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

@torch.inference_mode()
def extract_batch_txl_unknownness(
    model: nn.Module,
    hidden_states: tuple[torch.Tensor, ...],
    prompt_lens: list[int],
    seq_lens: list[int],
    metrics: list[str],
    temperature: float = 1.0,
    t_chunk: int = 256,
) -> list[dict[str, np.ndarray]]:
    norm = _get_final_norm(model)
    lm_head = model.get_output_embeddings()
    if lm_head is None:
        raise ValueError("Model does not expose an output unembedding head.")

    layers = hidden_states[1:]
    bsz = len(prompt_lens)
    device = layers[0].device

    # Preallocate tiny [T_i, L] fp16 tensors on GPU (eliminates per-layer/chunk CPU syncs).
    n_layers = len(layers)
    spans = [(max(0, prompt_lens[i] - 1), max(max(0, prompt_lens[i] - 1), seq_lens[i] - 1)) for i in range(bsz)]
    bufs: list[dict[str, torch.Tensor]] = [
        {m: torch.empty((end - start, n_layers), dtype=torch.float16, device=device) for m in metrics}
        for start, end in spans
    ]

    for l_idx, h_l in enumerate(layers):
        for i, (start, end) in enumerate(spans):
            if end <= start:
                continue
            # Only run lm_head on response tokens, chunked along T to cap peak VRAM.
            for s in range(start, end, t_chunk):
                e = min(end, s + t_chunk)
                logits_c = lm_head(norm(h_l[i, s:e, :]))  # [c, V] in bf16
                u_dict = compute_unknownness_v(logits_c, metrics=metrics, temperature=temperature)
                for m, val in u_dict.items():
                    bufs[i][m][s - start : e - start, l_idx] = val.to(torch.float16)
                del logits_c

    # Single GPU -> CPU transfer per sample/metric.
    return [{m: t.cpu().numpy() for m, t in d.items()} for d in bufs]
