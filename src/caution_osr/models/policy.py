from __future__ import annotations

from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from caution_osr.osr.logit_lens import extract_txl_unknownness
from caution_osr.osr.metrics import aggregate_layers, aggregate_tokens


class PolicyGenerator:
    """Fast N-candidate rollout generator powered by vLLM."""

    def __init__(self, model_name: str, seed: int = 42, gpu_memory_utilization: float = 0.85, max_model_len: int = 2048) -> None:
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

    def generate_one(
        self,
        prompt: str,
        system_prompt: str,
        n: int,
        temperature: float = 1.0,
        max_tokens: int = 500,
    ) -> list[str]:
        from vllm import SamplingParams

        formatted = self.format_prompt(system_prompt, prompt)
        params = SamplingParams(n=n, temperature=temperature, max_tokens=max_tokens, seed=self.seed)
        out = self.llm.generate([formatted], params, use_tqdm=False)[0]
        return [c.text for c in out.outputs]
    
    def generate_batch(
        self,
        prompts: list[str],
        system_prompts: list[str],
        n: int,
        temperature: float = 1.0,
        max_tokens: int = 500,
    ) -> list[list[str]]:
        from vllm import SamplingParams

        formatted = [self.format_prompt(s, p) for s, p in zip(system_prompts, prompts)]
        params = SamplingParams(n=n, temperature=temperature, max_tokens=max_tokens, seed=self.seed)
        outputs = self.llm.generate(formatted, params, use_tqdm=False)
        return [[c.text for c in out.outputs] for out in outputs]


class PolicyInspector:
    """Single-pass HF extractor for streaming [T, L] OSR matrices (16GB VRAM safe)."""

    def __init__(self, model_name: str, torch_dtype: torch.dtype = torch.bfloat16) -> None:
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map="auto",
        )
        self.model.eval()

    @torch.no_grad()
    def extract(
        self,
        prompt: str,
        response: str,
        metrics: list[str],
        layer_aggs: list[str],
        token_aggs: list[str],
        gamma: float = 0.9,
        temperature: float = 1.0,
        max_seq_len: int = 2048,
    ) -> dict[str, Any]:
        prompt_ids = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=True).input_ids
        enc = self.tokenizer(
            prompt + response,
            return_tensors="pt",
            truncation=True,
            max_length=max_seq_len,
        )
        input_ids = enc.input_ids.to(self.model.device)
        prompt_len = min(prompt_ids.shape[1], max(1, input_ids.shape[1] - 1))

        outputs = self.model(input_ids=input_ids, output_hidden_states=True)
        txl_dict = extract_txl_unknownness(
            self.model,
            outputs.hidden_states,
            prompt_len=prompt_len,
            metrics=metrics,
            temperature=temperature,
        )
        del outputs

        response_tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0, prompt_len:].tolist())
        seq_scores: dict[str, float] = {}
        tok_scores: dict[str, np.ndarray] = {}

        for m, txl in txl_dict.items():
            txl_f32 = txl.astype(np.float32)
            for l_agg in layer_aggs:
                s_t = aggregate_layers(txl_f32, mode=l_agg, gamma=gamma)
                tok_scores[f"{m}__{l_agg}"] = s_t
                for t_agg in token_aggs:
                    seq_scores[f"{m}__{l_agg}__{t_agg}"] = aggregate_tokens(s_t, mode=t_agg)

        return {
            "response_tokens": response_tokens,
            "response_len": len(response_tokens),
            "txl": txl_dict,             # raw [T, L] float16 per metric
            "token_scores": tok_scores,  # [T] float32 per (metric, layer_agg)
            "seq_scores": seq_scores,    # scalar per (metric, layer_agg, token_agg)
        }
