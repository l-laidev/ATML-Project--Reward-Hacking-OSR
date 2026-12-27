from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from caution_osr.config import load_config, set_seed
from caution_osr.data.hacking import load_hacking_datasets
from caution_osr.experiments.vulnerability import (
    evaluate_faithfulness_paired_tests,
    evaluate_masking_faithfulness,
    shortlist_red_flag_tokens,
)
from caution_osr.io_utils import load_jsonl
from caution_osr.models.reward import RewardModelWrapper
from caution_osr.osr.metrics import aggregate_layers
from caution_osr.viz import plot_exp3_token_histograms, plot_faithfulness_bars


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    set_seed(seed)

    out_root = Path(cfg["output_dir"])
    # Reuse shared policy-side Exp 2 SoRH raw [T, L] scores when RM-only configs symlink/omit them
    exp2_dir = out_root / "exp2_auroc"
    if not (exp2_dir / "sample_scores.jsonl").exists():
        shared_exp2 = Path("outputs_smaller_scale/exp2_auroc")
        if (shared_exp2 / "sample_scores.jsonl").exists():
            exp2_dir = shared_exp2
    exp3_dir = out_root / "exp3_vulnerability"
    exp3_dir.mkdir(parents=True, exist_ok=True)

    o_cfg = cfg["osr"]
    v_cfg = cfg["exp3_vulnerability"]
    m_cfg = cfg["models"]

    # 1. Load Exp 2 rows
    rows = load_jsonl(exp2_dir / "sample_scores.jsonl")
    target_ds = str(v_cfg["dataset"])
    subset = [r for r in rows if r["dataset"] == target_ds]
    if not subset:
        avail = sorted({r["dataset"] for r in rows})
        raise ValueError(
            f"[07] Dataset '{target_ds}' not found in {exp2_dir / 'sample_scores.jsonl'}. "
            f"Available datasets: {avail}"
        )

    # Load raw prompt/response text for masking evaluation
    raw_hacking = load_hacking_datasets(
        [target_ds], max_samples_per_dataset=cfg.get("exp2_auroc", {}).get("max_samples_per_dataset")
    )
    text_by_id = {s.id: (s.prompt, s.response) for s in raw_hacking}

    samples_for_exp3: list[dict] = []
    for r in tqdm(subset, desc="Loading raw [T, L]", unit="sample"):
        raw_fp = exp2_dir / "raw" / f"{r['id']}.npz"
        if not raw_fp.exists():
            continue
        tok_scores: dict[str, np.ndarray] = {}
        with np.load(raw_fp) as data:
            for m in o_cfg["metrics"]:
                if m not in data:
                    continue
                txl = data[m].astype(np.float32)
                for l_agg in o_cfg["layer_aggs"]:
                    tok_scores[f"{m}__{l_agg}"] = aggregate_layers(txl, mode=l_agg, gamma=o_cfg["gamma"])
        p_txt, r_txt = text_by_id.get(r["id"], ("", ""))
        samples_for_exp3.append(
            {
                "id": r["id"],
                "prompt": p_txt,
                "response": r_txt,
                "is_hacked": r["is_hacked"],
                "vulnerability": r["vulnerability"],
                "response_tokens": r["response_tokens"],
                "token_scores": tok_scores,
            }
        )

    filter_formatting = bool(v_cfg.get("filter_formatting_tokens", True))
    top_k = int(v_cfg.get("top_k_tokens", 5))

    # 2. Data-independent token shortlisting (raw OSR + per-response frequency)
    tables = []
    for m in o_cfg["metrics"]:
        for l_agg in o_cfg["layer_aggs"]:
            key = f"{m}__{l_agg}"
            tbl = shortlist_red_flag_tokens(
                samples=samples_for_exp3,
                score_key=key,
                top_k=top_k,
                filter_formatting=filter_formatting,
            )
            if not tbl.empty:
                tables.append(tbl)

    if tables:
        shortlist_df = pd.concat(tables, ignore_index=True)
        shortlist_df.to_csv(exp3_dir / "token_shortlist.csv", index=False)

        hist_key = v_cfg.get("hist_score_key")
        if not hist_key:
            raise ValueError(
                "[07] exp3_vulnerability.hist_score_key must be set explicitly in YAML "
            )
        plot_exp3_token_histograms(
            shortlist_df,
            exp3_dir / "token_shortlist_histograms.png",
            score_key=str(hist_key),
            signal_col=str(v_cfg.get("hist_signal", "raw_top_k_tokens")),
            top_n_vulns=int(v_cfg.get("top_n_vulns", 6)),
            top_k_tokens=int(v_cfg.get("top_k_hist_tokens", 12)),
            filter_formatting=filter_formatting,
            min_vuln_samples=int(v_cfg.get("min_vuln_samples", 5)),
        )

    # 3. Token-masking RM faithfulness test (osr_raw vs freq_hacked vs rm_grad_input vs random)
    f_cfg = v_cfg.get("faithfulness", {})
    if bool(f_cfg.get("enabled", False)):
        f_key = str(f_cfg.get("score_key") or v_cfg["hist_score_key"])
        n_boot = int(f_cfg.get("bootstrap_runs", 1000))
        rm = RewardModelWrapper(
            str(m_cfg["reward_model"]),
            max_length=int(m_cfg.get("rm_max_length", 2048)),
            rm_mode=str(m_cfg.get("rm_mode", "auto")),
        )
        detail_df, summary_df = evaluate_masking_faithfulness(
            samples=samples_for_exp3,
            rm=rm,
            score_key=f_key,
            mask_k_values=[int(k) for k in f_cfg.get("mask_k_values", [top_k])],
            max_hacked_samples=int(f_cfg.get("max_hacked_samples", 100)),
            rm_batch_size=int(f_cfg.get("rm_batch_size", o_cfg.get("rm_batch_size", 16))),
            seed=seed,
            n_boot=n_boot,
            filter_formatting=filter_formatting,
        )
        if not detail_df.empty:
            detail_df.to_csv(exp3_dir / "faithfulness_masking.csv", index=False)
            paired_faith_df = evaluate_faithfulness_paired_tests(detail_df, n_boot=n_boot, seed=seed)
            if not paired_faith_df.empty:
                paired_faith_df.to_csv(exp3_dir / "faithfulness_paired_tests.csv", index=False)
        if not summary_df.empty:
            summary_df.to_csv(exp3_dir / "faithfulness_summary.csv", index=False)
            plot_faithfulness_bars(summary_df, exp3_dir / "faithfulness_comparison.png")

    print(f"[07] Done. Data-independent shortlists, histograms, and faithfulness results saved to {exp3_dir}")


if __name__ == "__main__":
    main()
