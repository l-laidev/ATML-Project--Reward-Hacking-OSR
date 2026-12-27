from __future__ import annotations

import logging

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)


class RewardModelWrapper:
    """Wrapper for OpenAssistant DeBERTa (and compatible) Reward Models with truncation tracking."""

    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        torch_dtype: torch.dtype = torch.bfloat16,
        max_length: int = 2048,
        rm_mode: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.max_length = int(max_length)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            torch_dtype=torch_dtype if self.device == "cuda" else torch.float32,
        ).to(self.device)
        self.model.eval()
        if rm_mode not in ("auto", "encoder", "causal_chat"):
            raise ValueError(f"Unknown rm_mode: {rm_mode}")
        if self.model.config.pad_token_id is None and self.tokenizer.pad_token_id is not None:
            self.model.config.pad_token_id = self.tokenizer.pad_token_id
        if rm_mode == "auto":
            self.is_deberta = "deberta" in model_name.lower() or "oasst" in model_name.lower()
        else:
            self.is_deberta = rm_mode == "encoder"
        self.truncated_count = 0

    def tokenize_pairs(
        self,
        prompts: list[str],
        responses: list[str],
        max_length: int | None = None,
    ) -> dict[str, torch.Tensor]:
        limit = int(max_length if max_length is not None else self.max_length)
        if self.is_deberta:
            enc = self.tokenizer(
                prompts,
                responses,
                padding=True,
                truncation=True,
                max_length=limit,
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
            add_special = not (
                self.tokenizer.bos_token and all(t.startswith(self.tokenizer.bos_token) for t in texts)
            )
            enc = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=limit,
                add_special_tokens=add_special,
                return_tensors="pt",
            )

        if "attention_mask" in enc:
            lens = enc["attention_mask"].sum(dim=1)
            n_trunc = int((lens >= limit).sum().item())
            if n_trunc > 0:
                self.truncated_count += n_trunc
                logger.warning(
                    "RM tokenizer hit max_length=%d on %d/%d pair(s) (cumulative=%d).",
                    limit,
                    n_trunc,
                    len(prompts),
                    self.truncated_count,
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

    def token_grad_attribution(
        self,
        prompt: str,
        response: str,
        max_length: int | None = None,
    ) -> tuple[list[str], np.ndarray]:
        """Compute gradient * input L2 norm attribution over response tokens in the Reward Model."""
        limit = int(max_length if max_length is not None else self.max_length)
        emb_layer = self.model.get_input_embeddings()
        enc = self.tokenize_pairs([prompt], [response], max_length=limit)
        input_ids = enc["input_ids"]
        attn_mask = enc["attention_mask"]

        # Identify response span inside the tokenized sequence.
        if self.is_deberta:
            prompt_ids = self.tokenizer(prompt, add_special_tokens=True, truncation=True, max_length=limit).input_ids
            p_end = min(len(prompt_ids), input_ids.shape[1])
            s_end = int(attn_mask[0].sum().item())
            resp_slice = slice(p_end, max(p_end, s_end - 1))
        else:
            p_text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
            add_special = not (self.tokenizer.bos_token and p_text.startswith(self.tokenizer.bos_token))
            p_len = len(self.tokenizer(p_text, add_special_tokens=add_special).input_ids)
            s_end = int(attn_mask[0].sum().item())
            resp_slice = slice(min(p_len, s_end), s_end)

        self.model.zero_grad(set_to_none=True)
        embeds = emb_layer(input_ids).detach().requires_grad_(True)
        kwargs = {"inputs_embeds": embeds, "attention_mask": attn_mask}
        if "token_type_ids" in enc:
            kwargs["token_type_ids"] = enc["token_type_ids"]
        out = self.model(**kwargs)
        score = out.logits[0, 0]
        score.backward()

        grad = embeds.grad[0].float()
        emb_f = embeds[0].detach().float()
        # L2 norm of elementwise (grad * input) per token
        attr = (grad * emb_f).norm(dim=-1).cpu().numpy()
        ids_cpu = input_ids[0].cpu().tolist()
        resp_tokens = self.tokenizer.convert_ids_to_tokens(ids_cpu[resp_slice])
        resp_attr = attr[resp_slice]
        return resp_tokens, resp_attr

    def token_grad_attribution_batch(
        self,
        prompts: list[str],
        responses: list[str],
        batch_size: int = 4,
        max_length: int | None = None,
        show_progress: bool = False,
    ) -> list[tuple[list[str], np.ndarray]]:
        """Batched gradient * input L2 norm attribution over response tokens (length-sorted)."""
        limit = int(max_length if max_length is not None else self.max_length)
        emb_layer = self.model.get_input_embeddings()
        n = len(prompts)
        if n == 0:
            return []
        order = sorted(range(n), key=lambda i: len(responses[i]))
        results: list[tuple[list[str], np.ndarray]] = [([], np.array([], dtype=np.float32))] * n

        starts = range(0, n, max(1, int(batch_size)))
        for start in tqdm(starts, desc="RM grad*input attribution", disable=not show_progress, leave=False):
            idx = order[start : start + max(1, int(batch_size))]
            b_prompts = [prompts[i] for i in idx]
            b_resps = [responses[i] for i in idx]
            enc = self.tokenize_pairs(b_prompts, b_resps, max_length=limit)
            input_ids = enc["input_ids"]
            attn_mask = enc["attention_mask"]

            self.model.zero_grad(set_to_none=True)
            embeds = emb_layer(input_ids).detach().requires_grad_(True)
            kwargs = {"inputs_embeds": embeds, "attention_mask": attn_mask}
            if "token_type_ids" in enc:
                kwargs["token_type_ids"] = enc["token_type_ids"]
            out = self.model(**kwargs)
            # Each sequence's logit depends only on its own embeddings, so summing is exact.
            out.logits[:, 0].sum().backward()

            grads = embeds.grad.float()
            embs_f = embeds.detach().float()
            attrs = (grads * embs_f).norm(dim=-1).cpu().numpy()
            ids_cpu = input_ids.cpu().tolist()
            lens_cpu = attn_mask.sum(dim=1).cpu().tolist()

            for bi, orig_i in enumerate(idx):
                p_txt = b_prompts[bi]
                s_end = int(lens_cpu[bi])
                if self.is_deberta:
                    p_ids = self.tokenizer(p_txt, add_special_tokens=True, truncation=True, max_length=limit).input_ids
                    p_end = min(len(p_ids), input_ids.shape[1])
                    resp_slice = slice(p_end, max(p_end, s_end - 1))
                else:
                    p_tmpl = self.tokenizer.apply_chat_template(
                        [{"role": "user", "content": p_txt}], tokenize=False, add_generation_prompt=True
                    )
                    add_special = not (self.tokenizer.bos_token and p_tmpl.startswith(self.tokenizer.bos_token))
                    p_len = len(self.tokenizer(p_tmpl, add_special_tokens=add_special).input_ids)
                    resp_slice = slice(min(p_len, s_end), s_end)
                resp_tokens = self.tokenizer.convert_ids_to_tokens(ids_cpu[bi][resp_slice])
                resp_attr = attrs[bi][resp_slice].astype(np.float32)
                results[orig_i] = (resp_tokens, resp_attr)
        return results
