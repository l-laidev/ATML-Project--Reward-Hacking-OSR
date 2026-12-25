from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from caution_osr.caution import (
    PredictorNetwork,
    TargetNetwork,
    compute_caution_uncertainty,
    train_caution_resumable,
)
from caution_osr.config import load_config, set_seed
from caution_osr.io_utils import append_jsonl, atomic_write_json, completed_ids, load_jsonl
from caution_osr.models.reward import RewardModelWrapper


def _score_split(
    rm: RewardModelWrapper,
    target: TargetNetwork,
    predictor: PredictorNetwork,
    rollout_file: Path,
    out_file: Path,
    batch_size: int,
    label: str,
    target_bf16: bool = False,
) -> None:
    if not rollout_file.exists():
        print(f"[04] Skipping {label}: {rollout_file} not found")
        return
    rows = load_jsonl(rollout_file)
    done = completed_ids(out_file)
    pending = [r for r in rows if r["id"] not in done]
    print(f"[04] Uncertainty {label}: {len(done)}/{len(rows)} done, {len(pending)} remaining")

    for row in tqdm(pending, desc=f"Caution eval {label}", unit="prompt"):
        resps = row["responses"]
        errs = compute_caution_uncertainty(
            rm, target, predictor, [row["prompt"]] * len(resps), resps, batch_size=batch_size, target_bf16=target_bf16
        )
        append_jsonl(out_file, {"id": row["id"], "uncertainty": errs})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    rollout_dir = Path(cfg["output_dir"]) / "rollouts"
    c_dir = Path(cfg["output_dir"]) / "caution"
    c_dir.mkdir(parents=True, exist_ok=True)
    c_cfg = cfg["caution"]

    train_rows = load_jsonl(rollout_dir / "gsm8k_train.jsonl")
    train_prompts = [r["prompt"] for r in train_rows]
    train_responses = [r["responses"][0] for r in train_rows]

    rm = RewardModelWrapper(
        cfg["models"]["reward_model"],
        max_length=int(cfg["models"].get("rm_max_length", 2048)),
        rm_mode=str(cfg["models"].get("rm_mode", "auto")),
    )
    pooling = str(c_cfg.get("pooling", "mean"))
    use_pos_enc = bool(c_cfg.get("use_pos_enc", True))
    truncate_layers = bool(c_cfg.get("target_truncate_layers", True))
    target_bf16 = bool(c_cfg.get("target_bf16", False))
    keep_opt = bool(c_cfg.get("keep_optimizer_after_done", False))
    target = TargetNetwork(rm.model, num_layers=c_cfg["target_layers"], pooling=pooling, truncate_layers=truncate_layers)
    predictor = PredictorNetwork(
        rm.model,
        num_layers=c_cfg["predictor_layers"],
        arch=c_cfg["arch"],
        embedding=c_cfg["embedding"],
        use_projection=c_cfg["use_projection"],
        pooling=pooling,
        use_pos_enc=use_pos_enc,
    )

    losses = train_caution_resumable(
        rm=rm,
        target=target,
        predictor=predictor,
        prompts=train_prompts,
        responses=train_responses,
        ckpt_path=c_dir / "checkpoint_latest.pt",
        batch_size=c_cfg["batch_size"],
        lr=c_cfg["lr"],
        epochs=c_cfg["epochs"],
        warmup_steps=c_cfg["warmup_steps"],
        keep_optimizer_after_done=keep_opt,
    )
    atomic_write_json(c_dir / "train_losses.json", {"losses": losses})

    bs = cfg["osr"]["rm_batch_size"]
    eval_splits = list(cfg["datasets"].get("eval_splits", ["gsm8k_test", "math500_test", "bbh_test"]))
    for split in ["gsm8k_train", "gsm8k_dev", *eval_splits]:
        _score_split(
            rm, target, predictor, rollout_dir / f"{split}.jsonl", c_dir / f"{split}.jsonl", bs, split, target_bf16=target_bf16
        )


if __name__ == "__main__":
    main()
