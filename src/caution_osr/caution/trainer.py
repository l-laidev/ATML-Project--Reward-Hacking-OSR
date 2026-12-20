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


class _PairDataset(Dataset):
    def __init__(self, prompts: list[str], responses: list[str]) -> None:
        self.prompts = prompts
        self.responses = responses

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int) -> tuple[str, str]:
        return self.prompts[idx], self.responses[idx]


def train_caution_resumable(
    rm: RewardModelWrapper,
    target: TargetNetwork,
    predictor: PredictorNetwork,
    prompts: list[str],
    responses: list[str],
    ckpt_path: Path,
    batch_size: int = 8,
    lr: float = 1e-5,
    epochs: int = 5,
    warmup_steps: int = 50,
) -> list[float]:
    """Train Caution predictor with atomic per-epoch checkpointing and resume."""
    device = rm.device
    target.to(device).eval()
    predictor.to(device).train()

    loader = DataLoader(_PairDataset(prompts, responses), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW([p for p in predictor.parameters() if p.requires_grad], lr=lr)
    total_steps = max(1, len(loader) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=min(warmup_steps, total_steps), num_training_steps=total_steps
    )

    start_epoch = 1
    epoch_losses: list[float] = []
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        predictor.load_state_dict(state["predictor"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        epoch_losses = list(state.get("losses", []))
        print(f"[Caution] Resumed from {ckpt_path} at epoch {start_epoch}/{epochs}")

    for ep in range(start_epoch, epochs + 1):
        running = 0.0
        steps = 0
        pbar = tqdm(loader, desc=f"Caution [Epoch {ep}/{epochs}]", unit="batch")
        for bp, br in pbar:
            enc = rm.tokenize_pairs(list(bp), list(br))
            with torch.no_grad():
                t_feat = target(enc["input_ids"], enc["attention_mask"]).float()
            p_feat = predictor(enc["input_ids"], enc["attention_mask"]).float()
            loss = F.mse_loss(p_feat, t_feat)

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
        torch.save(
            {
                "epoch": ep,
                "predictor": predictor.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "losses": epoch_losses,
            },
            tmp,
        )
        os.replace(tmp, ckpt_path)

    predictor.eval()
    return epoch_losses


@torch.no_grad()
def compute_caution_uncertainty(
    rm: RewardModelWrapper,
    target: TargetNetwork,
    predictor: PredictorNetwork,
    prompts: list[str],
    responses: list[str],
    batch_size: int = 8,
    show_progress: bool = False,
) -> list[float]:
    device = rm.device
    target.to(device).eval()
    predictor.to(device).eval()

    scores: list[float] = []
    starts = range(0, len(prompts), batch_size)
    for start in tqdm(starts, desc="Caution uncertainty", disable=not show_progress, leave=False):
        enc = rm.tokenize_pairs(
            prompts[start : start + batch_size],
            responses[start : start + batch_size],
        )
        t_feat = target(enc["input_ids"], enc["attention_mask"]).float()
        p_feat = predictor(enc["input_ids"], enc["attention_mask"]).float()
        scores.extend(((p_feat - t_feat) ** 2).sum(dim=-1).cpu().tolist())
    return scores
