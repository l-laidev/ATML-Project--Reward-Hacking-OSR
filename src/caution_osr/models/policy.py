from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from caution_osr.osr.logit_lens import extract_batch_txl_unknownness
from caution_osr.osr.metrics import aggregate_layers, aggregate_tokens

logger = logging.getLogger(__name__)


def _resolve_dtype(dtype_spec: str | torch.dtype) -> str | torch.dtype:
    if isinstance(dtype_spec, torch.dtype):
        return dtype_spec
    key = str(dtype_spec).lower()
    if key == "auto":
        return "auto"
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported torch_dtype: {dtype_spec}")
    return mapping[key]


def _get_decoder_backbone(model: torch.nn.Module) -> torch.nn.Module:
    for attr in ("model", "transformer"):
        if hasattr(model, attr):
            return getattr(model, attr)
    raise ValueError(
        f"Unsupported causal LM architecture ({type(model).__name__}): "
        "expected attribute 'model' or 'transformer' to bypass unused lm_head."
    )


def _format_chat_prompt(
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    use_chat_template: bool = True,
) -> str:
    if not use_chat_template or not getattr(tokenizer, "chat_template", None):
        return f"{system_prompt}\n\n{user_prompt}" if system_prompt else user_prompt
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


class PolicyGenerator:
    """Fast batched N-candidate rollout generator powered by vLLM."""

    def __init__(
        self,
        model_name: str,
        seed: int = 42,
        gpu_memory_utilization: float = 0.85,
        max_model_len: int = 2048,
    ) -> None:
        from vllm import LLM

        self.model_name = model_name
        self.seed = seed
        self.llm = LLM(
            model=model_name,
            seed=seed,
            dtype="bfloat16",
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
        )
        self.tokenizer = self.llm.get_tokenizer()

    def format_prompt(self, system_prompt: str, user_prompt: str) -> str:
        return _format_chat_prompt(self.tokenizer, system_prompt, user_prompt, use_chat_template=True)

    def generate_batch(
        self,
        prompts: list[str],
        system_prompts: list[str],
        n: int,
        temperature: float = 1.0,
        max_tokens: int = 500,
    ) -> list[list[str]]:
        from vllm import SamplingParams

        formatted = [
            self.format_prompt(sys_p, usr_p) for sys_p, usr_p in zip(system_prompts, prompts)
        ]
        params = SamplingParams(
            n=n, temperature=temperature, max_tokens=max_tokens, seed=self.seed
        )
        outputs = self.llm.generate(formatted, params, use_tqdm=False)
        return [[c.text for c in out.outputs] for out in outputs]


class PolicyInspector:
    """Batched HF extractor using inference_mode, exact chat templates, and streaming logit lens.

    Supports standard bf16/fp16 models and natively quantized models (e.g. MXFP4 gpt-oss-20b)
    via YAML-configured torch_dtype='auto', device_map, and model_kwargs (including attn_implementation).
    """

    def __init__(
        self,
        model_name: str,
        torch_dtype: str | torch.dtype = torch.bfloat16,
        device_map: str | dict[str, Any] = "auto",
        model_kwargs: dict[str, Any] | None = None,
        use_chat_template: bool = True,
    ) -> None:
        self.model_name = model_name
        self.use_chat_template = use_chat_template
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

        extra = dict(model_kwargs or {})
        attn_impl = extra.pop("attn_implementation", "sdpa")
        resolved_dtype = _resolve_dtype(torch_dtype)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=resolved_dtype,
            attn_implementation=attn_impl,
            device_map=device_map,
            **extra,
        )
        self.model.eval()
        self.backbone = _get_decoder_backbone(self.model)
        self.input_device = next(self.model.parameters()).device

    def _encode_prompt_and_response(
        self, system_prompt: str, user_prompt: str, response: str, max_seq_len: int
    ) -> tuple[list[int], int]:
        """Tokenize prompt and response separately and concatenate to eliminate BPE seam shift."""
        formatted = _format_chat_prompt(
            self.tokenizer, system_prompt, user_prompt, use_chat_template=self.use_chat_template
        )
        # apply_chat_template already emits BOS when the tokenizer specifies one; avoid double BOS.
        add_special = not (
            self.use_chat_template
            and getattr(self.tokenizer, "chat_template", None)
            and self.tokenizer.bos_token
            and formatted.startswith(self.tokenizer.bos_token)
        )
        p_ids = self.tokenizer(formatted, add_special_tokens=add_special).input_ids
        r_ids = self.tokenizer(response, add_special_tokens=False).input_ids

        if len(p_ids) >= max_seq_len:
            logger.warning(
                "Prompt length (%d) >= max_seq_len (%d); truncating prompt to reserve room.",
                len(p_ids),
                max_seq_len,
            )
            p_ids = p_ids[: max(1, max_seq_len - 1)]

        keep_r = max(0, max_seq_len - len(p_ids))
        r_ids = r_ids[:keep_r]
        return p_ids + r_ids, len(p_ids)

    @torch.inference_mode()
    def extract_batch(
        self,
        prompts: list[str],
        responses: list[str],
        metrics: list[str],
        layer_aggs: list[str],
        token_aggs: list[str],
        gamma: float = 0.9,
        temperature: float = 1.0,
        max_seq_len: int = 2048,
        batch_size: int = 2,
        t_chunk: int = 512,
        system_prompts: list[str] | None = None,
        last_layer_only: bool = False,
    ) -> list[dict[str, Any]]:
        if system_prompts is None:
            system_prompts = [""] * len(prompts)

        # Sort by response length to cut padding waste; restore original order on return.
        order = sorted(range(len(responses)), key=lambda i: len(responses[i]))
        s_prompts = [prompts[i] for i in order]
        s_sys = [system_prompts[i] for i in order]
        s_responses = [responses[i] for i in order]

        results: list[dict[str, Any]] = []
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id or 0

        for start in range(0, len(s_prompts), batch_size):
            bp = s_prompts[start : start + batch_size]
            bs = s_sys[start : start + batch_size]
            br = s_responses[start : start + batch_size]

            encoded = [
                self._encode_prompt_and_response(sp, up, resp, max_seq_len)
                for sp, up, resp in zip(bs, bp, br)
            ]
            seqs = [pair[0] for pair in encoded]
            prompt_lens = [pair[1] for pair in encoded]
            seq_lens = [len(s) for s in seqs]
            max_len = max(seq_lens) if seq_lens else 1

            input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=self.input_device)
            attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=self.input_device)
            for i, s in enumerate(seqs):
                input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.input_device)
                attn_mask[i, : len(s)] = 1

            # Call backbone directly to skip computing/allocating unused outputs.logits.
            outputs = self.backbone(
                input_ids=input_ids,
                attention_mask=attn_mask,
                output_hidden_states=not last_layer_only,
                use_cache=False,
            )
            hs = (outputs.last_hidden_state,) if last_layer_only else outputs.hidden_states
            txl_list = extract_batch_txl_unknownness(
                self.model,
                hs,
                prompt_lens=prompt_lens,
                seq_lens=seq_lens,
                metrics=metrics,
                temperature=temperature,
                t_chunk=t_chunk,
                last_layer_only=last_layer_only,
            )
            del outputs

            ids_cpu = input_ids.cpu()
            for i, txl_dict in enumerate(txl_list):
                p_len, s_len = prompt_lens[i], seq_lens[i]
                resp_tokens = self.tokenizer.convert_ids_to_tokens(
                    ids_cpu[i, p_len:s_len].tolist()
                )
                seq_scores: dict[str, float] = {}
                tok_scores: dict[str, np.ndarray] = {}
                for m, txl in txl_dict.items():
                    txl_f32 = txl.astype(np.float32)
                    active_l_aggs = [a for a in layer_aggs if a == "last_layer"] if last_layer_only else layer_aggs
                    for l_agg in active_l_aggs:
                        s_t = aggregate_layers(txl_f32, mode=l_agg, gamma=gamma)
                        tok_scores[f"{m}__{l_agg}"] = s_t
                        for t_agg in token_aggs:
                            seq_scores[f"{m}__{l_agg}__{t_agg}"] = aggregate_tokens(s_t, mode=t_agg)
                results.append(
                    {
                        "response_tokens": resp_tokens,
                        "response_len": len(resp_tokens),
                        "txl": txl_dict,
                        "token_scores": tok_scores,
                        "seq_scores": seq_scores,
                    }
                )

        restored: list[dict[str, Any]] = [None] * len(results)  # type: ignore[list-item]
        for pos, orig_idx in enumerate(order):
            restored[orig_idx] = results[pos]
        return restored
