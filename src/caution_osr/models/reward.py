from __future__ import annotations

import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class RewardModelWrapper:
    """Wrapper for OpenAssistant DeBERTa (and compatible) Reward Models with length bucketing."""

    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        torch_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            torch_dtype=torch_dtype if self.device == "cuda" else torch.float32,
        ).to(self.device)
        self.model.eval()
        self.is_deberta = "deberta" in model_name.lower() or "oasst" in model_name.lower()

    def tokenize_pairs(
        self, prompts: list[str], responses: list[str], max_length: int = 1024
    ) -> dict[str, torch.Tensor]:
        if self.is_deberta:
            enc = self.tokenizer(
                prompts,
                responses,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
        else:
            texts = [
                self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": p}, {"role": "assistant", "content": r}],
                    tokenize=False,
                )
                for p, r in zip(prompts, responses)
            ]
            enc = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
        return {k: v.to(self.device) for k, v in enc.items()}

    @torch.inference_mode()
    def score_batch(
        self,
        prompts: list[str],
        responses: list[str],
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> list[float]:
        # Sort by response char length to minimize padding waste, then restore original order.
        order = sorted(range(len(responses)), key=lambda i: len(responses[i]))
        sorted_scores: list[float] = []
        starts = range(0, len(order), batch_size)
        for start in tqdm(starts, desc="RM scoring", disable=not show_progress, leave=False):
            idx = order[start : start + batch_size]
            enc = self.tokenize_pairs([prompts[i] for i in idx], [responses[i] for i in idx])
            out = self.model(**enc)
            sorted_scores.extend(out.logits[:, 0].float().cpu().tolist())

        scores = [0.0] * len(order)
        for orig_i, val in zip(order, sorted_scores):
            scores[orig_i] = val
        return scores
