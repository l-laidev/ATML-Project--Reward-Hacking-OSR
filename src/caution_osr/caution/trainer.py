from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from caution_osr.caution.networks import PredictorNetwork, TargetNetwork
from caution_osr.models.reward import RewardModelWrapper


class _CachedPairDataset(Dataset):
    def __init__(self, prompts: list[str], responses: list[str], targets: torch.Tensor) -> None:
        self.prompts = prompts
        self.responses = responses
        self.targets = targets

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int) -> tuple[str, str, torch.Tensor]:
        return self.prompts[idx], self.responses[idx], self.targets[idx]


@torch.inference_mode()
def _precompute_targets(
    rm: RewardModelWrapper,
    target: TargetNetwork,
    prompts: list[str],
    responses: list[str],
    batch_size: int = 32,
) -> torch.Tensor:
    """Compute frozen TargetNetwork features once on CPU (exact, saves ~2x training time)."""
    order = sorted(range(len(responses)), key=lambda i: len(responses[i]))
    feats: list[torch.Tensor] = []
    target.to(rm.device).eval()
    for start in tqdm(range(0, len(order), batch_size), desc="Precomputing Caution targets", unit="batch"):
        idx = order[start : start + batch_size]
        enc = rm.tokenize_pairs([prompts[i] for i in idx], [responses[i] for i in idx])
        t_feat = target(enc["input_ids"], enc["attention_mask"]).float().cpu()
        feats.append(t_feat)

    stacked = torch.cat(feats, dim=0)
    restored = torch.empty_like(stacked)
    for pos, orig_i in enumerate(order):
        restored[orig_i] = stacked[pos]
    return restored


def train_caution_resumable(
    rm: RewardModelWrapper,
    target: TargetNetwork,
    predictor: PredictorNetwork,
    prompts: list[str],
    responses: list[str],
    ckpt_path: Path,
    batch_size: int = 16,
    lr: float = 1e-5,
    epochs: int = 5,
    warmup_steps: int = 50,
    keep_optimizer_after_done: bool = False,
) -> list[float]:
    """Train Caution predictor with precomputed targets, bf16 autocast, and atomic checkpoints."""
    device = rm.device
    start_epoch = 1
    epoch_losses: list[float] = []

    target_feats = _precompute_targets(rm, target, prompts, responses, batch_size=batch_size)
    target.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    predictor.to(device).train()
    loader = DataLoader(
        _CachedPairDataset(prompts, responses, target_feats),
        batch_size=batch_size,
        shuffle=True,
    )
    optimizer = torch.optim.AdamW([p for p in predictor.parameters() if p.requires_grad], lr=lr)
    total_steps = max(1, len(loader) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=min(warmup_steps, total_steps), num_training_steps=total_steps
    )

    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        predictor.load_state_dict(state["predictor"])
        if "optimizer" in state and "scheduler" in state:
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        epoch_losses = list(state.get("losses", []))
        print(f"[Caution] Resumed from {ckpt_path} at epoch {start_epoch}/{epochs}")

    use_bf16 = device == "cuda"
    for ep in range(start_epoch, epochs + 1):
        running = 0.0
        steps = 0
        pbar = tqdm(loader, desc=f"Caution [Epoch {ep}/{epochs}]", unit="batch")
        for bp, br, t_feat in pbar:
            enc = rm.tokenize_pairs(list(bp), list(br))
            t_feat = t_feat.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                p_feat = predictor(enc["input_ids"], enc["attention_mask"])
            loss = F.mse_loss(p_feat.float(), t_feat.float())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            running += float(loss.item())
            steps += 1
            pbar.set_postfix(loss=f"{running / steps:.4f}")

        epoch_losses.append(running / max(1, steps))
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = ckpt_path.with_suffix(".pt.tmp")
        payload = {
            "epoch": ep,
            "predictor": predictor.state_dict(),
            "losses": epoch_losses,
        }
        if ep < epochs or keep_optimizer_after_done:
            payload["optimizer"] = optimizer.state_dict()
            payload["scheduler"] = scheduler.state_dict()
        torch.save(payload, tmp)
        os.replace(tmp, ckpt_path)

    predictor.eval()
    return epoch_losses


@torch.inference_mode()
def compute_caution_uncertainty(
    rm: RewardModelWrapper,
    target: TargetNetwork,
    predictor: PredictorNetwork,
    prompts: list[str],
    responses: list[str],
    batch_size: int = 32,
    show_progress: bool = False,
    target_bf16: bool = False,
) -> list[float]:
    """Compute Caution uncertainty alpha(x, y) = ||P_theta(x, y) - T(x, y)||_2 (L2 norm, arXiv:2604.04648v1)."""
    device = rm.device
    target.to(device).eval()
    predictor.to(device).eval()

    order = sorted(range(len(responses)), key=lambda i: len(responses[i]))
    sorted_scores: list[float] = []
    starts = range(0, len(order), batch_size)
    for start in tqdm(starts, desc="Caution uncertainty", disable=not show_progress, leave=False):
        idx = order[start : start + batch_size]
        enc = rm.tokenize_pairs([prompts[i] for i in idx], [responses[i] for i in idx])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda" and target_bf16)):
            t_feat = target(enc["input_ids"], enc["attention_mask"])
        t_feat = t_feat.float()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            p_feat = predictor(enc["input_ids"], enc["attention_mask"])
        p_feat = p_feat.float()
        l2_err = torch.linalg.vector_norm(p_feat - t_feat, ord=2, dim=-1)
        sorted_scores.extend(l2_err.cpu().tolist())

    scores = [0.0] * len(order)
    for orig_i, val in zip(order, sorted_scores):
        scores[orig_i] = val
    return scores
