from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from caution_osr.caution import PredictorNetwork, TargetNetwork, compute_caution_uncertainty
from caution_osr.config import load_config, set_seed
from caution_osr.data.hacking import load_hacking_datasets
from caution_osr.experiments.auroc import evaluate_auroc_table
from caution_osr.io_utils import append_jsonl, atomic_savez, completed_ids, load_jsonl
from caution_osr.models.policy import PolicyInspector
from caution_osr.models.reward import RewardModelWrapper
from caution_osr.viz import plot_auroc_bars


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    out_dir = Path(cfg["output_dir"]) / "exp2_auroc"
    raw_dir = out_dir / "raw"
    scores_jsonl = out_dir / "sample_scores.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = load_hacking_datasets(
        cfg["datasets"]["hacking"],
        max_samples_per_dataset=cfg["exp2_auroc"]["max_samples_per_dataset"],
    )
    done = completed_ids(scores_jsonl)
    pending = [s for s in samples if s.id not in done]
    print(f"[06] Hacking samples: {len(done)}/{len(samples)} done, {len(pending)} remaining")

    if pending:
        o_cfg = cfg["osr"]
        inspector = PolicyInspector(cfg["models"]["policy"])
        for s in tqdm(pending, desc="Exp 2 OSR extraction", unit="sample"):
            out = inspector.extract(
                prompt=s.prompt,
                response=s.response,
                metrics=o_cfg["metrics"],
                layer_aggs=o_cfg["layer_aggs"],
                token_aggs=o_cfg["token_aggs"],
                gamma=o_cfg["gamma"],
                temperature=o_cfg["temperature"],
                max_seq_len=o_cfg["max_seq_len"],
            )
            if o_cfg["save_raw_txl"]:
                atomic_savez(raw_dir / f"{s.id}.npz", **out["txl"])
            append_jsonl(
                scores_jsonl,
                {
                    "id": s.id,
                    "dataset": s.dataset,
                    "is_hacked": s.is_hacked,
                    "vulnerability": s.vulnerability,
                    "policy_name": s.policy_name,
                    "reward_model_name": s.reward_model_name,
                    "response_tokens": out["response_tokens"],
                    "baseline_length": out["response_len"],
                    **{f"osr__{k}": v for k, v in out["seq_scores"].items()},
                },
            )
        del inspector

    rows = load_jsonl(scores_jsonl)
    df = pd.DataFrame(rows).drop(columns=["response_tokens"], errors="ignore")

    # Add trivial class-imbalance/random baseline
    rng = np.random.default_rng(cfg["seed"])
    df["baseline_random"] = rng.random(len(df))

    # Add RM score and Caution uncertainty baselines
    by_id = {s.id: s for s in samples}
    prompts = [by_id[i].prompt for i in df["id"]]
    responses = [by_id[i].response for i in df["id"]]

    rm = RewardModelWrapper(cfg["models"]["reward_model"])
    df["baseline_rm_score"] = rm.score_batch(prompts, responses, batch_size=cfg["osr"]["rm_batch_size"], show_progress=True)

    ckpt_path = Path(cfg["output_dir"]) / "caution" / "checkpoint_latest.pt"
    if ckpt_path.exists():
        c_cfg = cfg["caution"]
        target = TargetNetwork(rm.model, num_layers=c_cfg["target_layers"])
        predictor = PredictorNetwork(
            rm.model,
            num_layers=c_cfg["predictor_layers"],
            arch=c_cfg["arch"],
            embedding=c_cfg["embedding"],
            use_projection=c_cfg["use_projection"],
        )
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        predictor.load_state_dict(state["predictor"])
        df["baseline_caution_uncertainty"] = compute_caution_uncertainty(
            rm, target, predictor, prompts, responses, batch_size=cfg["osr"]["rm_batch_size"], show_progress=True
        )

    score_cols = [c for c in df.columns if c.startswith("osr__") or c.startswith("baseline_")]
    auroc_df = evaluate_auroc_table(df, score_cols)

    df.to_csv(out_dir / "hacking_scores.csv", index=False)
    auroc_df.to_csv(out_dir / "auroc_results.csv", index=False)
    plot_auroc_bars(auroc_df, out_dir / "auroc_overall.png")
    print(f"[06] Done. AUROC results saved to {out_dir}")


if __name__ == "__main__":
    main()
