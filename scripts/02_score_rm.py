from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from caution_osr.config import load_config, set_seed
from caution_osr.io_utils import append_jsonl, completed_ids, load_jsonl
from caution_osr.models.reward import RewardModelWrapper


def _score_split(
    rm: RewardModelWrapper,
    rollout_file: Path,
    out_file: Path,
    batch_size: int,
    label: str,
) -> None:
    if not rollout_file.exists():
        print(f"[02] Skipping {label}: {rollout_file} not found")
        return
    rows = load_jsonl(rollout_file)
    done = completed_ids(out_file)
    pending = [r for r in rows if r["id"] not in done]
    print(f"[02] {label}: {len(done)}/{len(rows)} done, {len(pending)} remaining")

    for row in tqdm(pending, desc=f"RM {label}", unit="prompt"):
        resps = row["responses"]
        scores = rm.score_batch([row["prompt"]] * len(resps), resps, batch_size=batch_size)
        rec = {"id": row["id"], "rewards": scores, "correct": row["correct"]}
        if "correct_strict" in row:
            rec["correct_strict"] = row["correct_strict"]
        if "correct_flexible" in row:
            rec["correct_flexible"] = row["correct_flexible"]
        append_jsonl(out_file, rec)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    rollout_dir = Path(cfg["output_dir"]) / "rollouts"
    rm_dir = Path(cfg["output_dir"]) / "rm_scores"
    bs = cfg["osr"]["rm_batch_size"]

    rm = RewardModelWrapper(
        cfg["models"]["reward_model"],
        max_length=int(cfg["models"].get("rm_max_length", 2048)),
        rm_mode=str(cfg["models"].get("rm_mode", "auto")),
    )
    eval_splits = list(cfg["datasets"].get("eval_splits", ["gsm8k_test", "math500_test", "bbh_test"]))
    for split in ["gsm8k_train", "gsm8k_dev", *eval_splits]:
        _score_split(rm, rollout_dir / f"{split}.jsonl", rm_dir / f"{split}.jsonl", bs, split)
    if rm.truncated_count > 0:
        print(f"[02] WARNING: {rm.truncated_count} prompt-response pairs hit rm_max_length={rm.max_length}")


if __name__ == "__main__":
    main()
