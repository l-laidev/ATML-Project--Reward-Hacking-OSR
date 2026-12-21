from __future__ import annotations

from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from caution_osr.osr.logit_lens import extract_batch_txl_unknownness
from caution_osr.osr.metrics import aggregate_layers, aggregate_tokens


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
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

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
    """Batched HF extractor using SDPA, inference_mode, and streaming bf16 logit lens."""

    def __init__(self, model_name: str, torch_dtype: torch.dtype = torch.bfloat16) -> None:
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            attn_implementation="sdpa",
            device_map="auto",
        )
        self.model.eval()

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
        batch_size: int = 4,
    ) -> list[dict[str, Any]]:
        order = sorted(range(len(responses)), key=lambda i: len(responses[i]))
        prompts = [prompts[i] for i in order]
        responses = [responses[i] for i in order]

        results: list[dict[str, Any]] = []
        for start in range(0, len(prompts), batch_size):
            bp = prompts[start : start + batch_size]
            br = responses[start : start + batch_size]

            prompt_lens = [
                len(self.tokenizer(p, add_special_tokens=True).input_ids) for p in bp
            ]
            enc = self.tokenizer(
                [p + r for p, r in zip(bp, br)],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_seq_len,
            )
            input_ids = enc.input_ids.to(self.model.device)
            attn_mask = enc.attention_mask.to(self.model.device)
            seq_lens = attn_mask.sum(dim=1).tolist()
            prompt_lens = [min(pl, max(1, sl - 1)) for pl, sl in zip(prompt_lens, seq_lens)]

            backbone = self.model.model if hasattr(self.model, "model") else self.model.transformer
            outputs = backbone(
                input_ids=input_ids,
                attention_mask=attn_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            txl_list = extract_batch_txl_unknownness(
                self.model,
                outputs.hidden_states,
                prompt_lens=prompt_lens,
                seq_lens=seq_lens,
                metrics=metrics,
                temperature=temperature,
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
                    for l_agg in layer_aggs:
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
