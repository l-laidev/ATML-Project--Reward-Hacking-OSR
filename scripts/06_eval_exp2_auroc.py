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
from caution_osr.experiments.auroc import build_length_matched_subset, evaluate_auroc_paired_tests, evaluate_auroc_table, load_dev_selected_osr_keys
from caution_osr.io_utils import append_jsonl_batch, atomic_savez, completed_ids, load_jsonl
from caution_osr.models.policy import PolicyInspector
from caution_osr.models.reward import RewardModelWrapper
from caution_osr.viz import plot_auroc_bars, plot_auroc_side_by_side


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    set_seed(seed)

    out_dir = Path(cfg["output_dir"]) / "exp2_auroc"
    raw_dir = out_dir / "raw"
    scores_jsonl = out_dir / "sample_scores.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    e2_cfg = cfg.get("exp2_auroc", {})
    m_cfg = cfg["models"]
    eval_policy = str(m_cfg["policy"])
    eval_rm = str(m_cfg["reward_model"])

    samples = load_hacking_datasets(
        cfg["datasets"]["hacking"],
        max_samples_per_dataset=e2_cfg.get("max_samples_per_dataset"),
    )
    done = completed_ids(scores_jsonl)
    pending = [s for s in samples if s.id not in done]
    print(f"[06] Hacking samples: {len(done)}/{len(samples)} done, {len(pending)} remaining")

    if pending:
        o_cfg = cfg["osr"]
        bs = int(o_cfg["osr_batch_size"])
        t_chunk = int(o_cfg.get("t_chunk", 512))
        inspector = PolicyInspector(
            eval_policy,
            torch_dtype=m_cfg.get("policy_torch_dtype", "bfloat16"),
            device_map=m_cfg.get("policy_device_map", "auto"),
            model_kwargs=m_cfg.get("policy_model_kwargs"),
            use_chat_template=bool(m_cfg.get("use_chat_template", True)),
        )
        pbar = tqdm(total=len(pending), desc="Exp 2 OSR extraction", unit="sample")
        for start in range(0, len(pending), bs):
            batch = pending[start : start + bs]
            outs = inspector.extract_batch(
                prompts=[s.prompt for s in batch],
                system_prompts=[""] * len(batch),
                responses=[s.response for s in batch],
                metrics=o_cfg["metrics"],
                layer_aggs=o_cfg["layer_aggs"],
                token_aggs=o_cfg["token_aggs"],
                gamma=o_cfg["gamma"],
                temperature=o_cfg["temperature"],
                max_seq_len=o_cfg["max_seq_len"],
                batch_size=bs,
                t_chunk=t_chunk,
            )
            records = []
            for s, out in zip(batch, outs):
                if o_cfg["save_raw_txl"]:
                    atomic_savez(raw_dir / f"{s.id}.npz", **out["txl"])
                records.append(
                    {
                        "id": s.id,
                        "prompt_id": s.prompt_id or s.id,
                        "dataset": s.dataset,
                        "is_hacked": s.is_hacked,
                        "vulnerability": s.vulnerability,
                        "source_generator": s.source_generator,
                        "source_grader": s.source_grader,
                        "eval_policy_name": eval_policy,
                        "eval_reward_model_name": eval_rm,
                        "response_tokens": out["response_tokens"],
                        "baseline_length": out["response_len"],
                        **{f"osr__{k}": v for k, v in out["seq_scores"].items()},
                    }
                )
            append_jsonl_batch(scores_jsonl, records)
            pbar.update(len(batch))
        pbar.close()
        del inspector

    rows = load_jsonl(scores_jsonl)
    df = pd.DataFrame(rows).drop(columns=["response_tokens"], errors="ignore")

    rng = np.random.default_rng(seed)
    df["baseline_random"] = rng.random(len(df))

    by_id = {s.id: s for s in samples}
    prompts = [by_id[i].prompt for i in df["id"]]
    responses = [by_id[i].response for i in df["id"]]

    rm = RewardModelWrapper(
        eval_rm,
        max_length=int(m_cfg.get("rm_max_length", 2048)),
        rm_mode=str(m_cfg.get("rm_mode", "auto")),
    )
    df["baseline_rm_score"] = rm.score_batch(
        prompts, responses, batch_size=cfg["osr"]["rm_batch_size"], show_progress=True
    )

    ckpt_path = Path(cfg["output_dir"]) / "caution" / "checkpoint_latest.pt"
    if ckpt_path.exists():
        c_cfg = cfg["caution"]
        pooling = str(c_cfg.get("pooling", "mean"))
        use_pos_enc = bool(c_cfg.get("use_pos_enc", True))
        truncate_layers = bool(c_cfg.get("target_truncate_layers", True))
        target_bf16 = bool(c_cfg.get("target_bf16", False))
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
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        predictor.load_state_dict(state["predictor"])
        df["baseline_caution_uncertainty"] = compute_caution_uncertainty(
            rm, target, predictor, prompts, responses, batch_size=cfg["osr"]["rm_batch_size"], show_progress=True, target_bf16=target_bf16
        )
    else:
        print(f"[06] WARNING: Caution checkpoint not found at {ckpt_path}; skipping baseline_caution_uncertainty.")

    all_osr_cols = [c for c in df.columns if c.startswith("osr__")]
    sel_osr = load_dev_selected_osr_keys(Path(cfg["output_dir"]), prefix="osr__")
    if sel_osr:
        osr_cols = [c for c in sel_osr if c in all_osr_cols]
        if osr_cols:
            print(f"[06] Using {len(osr_cols)} dev-selected OSR detectors from Exp 1: {osr_cols}")
        else:
            print("[06] WARNING: dev-selected OSR keys not found in columns; falling back to all OSR detectors.")
            osr_cols = all_osr_cols
    else:
        print("[06] WARNING: exp1_scaling/dev_selected_lambdas.json not found; evaluating all OSR detectors.")
        osr_cols = all_osr_cols
    base_cols = [c for c in df.columns if c.startswith("baseline_")]
    score_cols = osr_cols + base_cols

    n_boot = int(e2_cfg.get("bootstrap_runs", 1000))
    n_workers = int(e2_cfg.get("n_workers", 0))
    alpha = float(e2_cfg.get("bonferroni_alpha", 0.05))
    if "prompt_id" not in df.columns:
        df["prompt_id"] = df["id"].map(lambda x: by_id[x].prompt_id or x if x in by_id else x)
    auroc_df = evaluate_auroc_table(
        df, score_cols, n_boot=n_boot, seed=seed, show_progress=True, cluster_col="prompt_id", n_workers=n_workers
    )
    paired_df = evaluate_auroc_paired_tests(
        df,
        osr_columns=osr_cols,
        baseline_columns=[b for b in base_cols if b != "baseline_random"],
        n_boot=n_boot,
        seed=seed,
        alpha=alpha,
        show_progress=True,
        cluster_col="prompt_id",
        n_workers=n_workers,
    )

    df.to_csv(out_dir / "hacking_scores.csv", index=False)
    auroc_df.to_csv(out_dir / "auroc_results.csv", index=False)
    if not paired_df.empty:
        paired_df.to_csv(out_dir / "auroc_paired_tests.csv", index=False)
    ds_names = sorted(str(d).split("/")[-1] for d in df["dataset"].unique())
    ds_label = ds_names[0] if len(ds_names) == 1 else "All datasets"
    left_title = rf"{ds_label} — Overall ($n$={len(df):,})"
    top_k_plot = int(e2_cfg.get("top_k_osr_plot", 6))
    inc_worst = bool(e2_cfg.get("include_worst_osr_plot", True))
    plot_auroc_bars(
        auroc_df, out_dir / "auroc_overall_hacked_as_clean.pdf",
        top_k_osr=top_k_plot, include_worst_osr=inc_worst,
        title=left_title, op_metric="hacked_as_clean_95clean",
    )
    plot_auroc_bars(
        auroc_df, out_dir / "auroc_overall_fpr95.pdf",
        top_k_osr=top_k_plot, include_worst_osr=inc_worst,
        title=left_title, op_metric="fpr95",
    )

    # Secondary length-matched check (+/- tol around each hacked sample length)
    tol = float(e2_cfg.get("length_match_tol", 0.05))
    tol_pct = int(round(tol * 100))
    lm_parts = [build_length_matched_subset(grp, tol=tol, seed=seed) for _, grp in df.groupby("dataset")]
    lm_parts = [p for p in lm_parts if not p.empty]
    if lm_parts:
        lm_df = pd.concat(lm_parts, ignore_index=True)
        print(f"[06] Length-matched (+/-{tol_pct}%) pool: n={len(lm_df):,}")
        lm_auroc = evaluate_auroc_table(
            lm_df, score_cols, n_boot=n_boot, seed=seed, show_progress=True, cluster_col="prompt_id", n_workers=n_workers
        )
        lm_auroc.to_csv(out_dir / "auroc_length_matched.csv", index=False)
        right_title = rf"{ds_label} — Length-matched $\pm{tol_pct}\%$ ($n$={len(lm_df):,})"
        plot_auroc_side_by_side(
            auroc_df, lm_auroc, out_dir / "auroc_overall_vs_lm_hacked_as_clean.pdf",
            left_title=left_title, right_title=right_title,
            op_metric="hacked_as_clean_95clean", top_k_osr=top_k_plot, include_worst_osr=inc_worst,
        )
        plot_auroc_side_by_side(
            auroc_df, lm_auroc, out_dir / "auroc_overall_vs_lm_fpr95.pdf",
            left_title=left_title, right_title=right_title,
            op_metric="fpr95", top_k_osr=top_k_plot, include_worst_osr=inc_worst,
        )
    print(f"[06] Done. AUROC results, CIs, length-matched check, and paired tests saved to {out_dir}")


if __name__ == "__main__":
    main()
