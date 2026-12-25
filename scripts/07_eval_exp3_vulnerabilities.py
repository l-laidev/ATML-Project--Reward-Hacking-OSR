from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from caution_osr.config import load_config, set_seed
from caution_osr.data.hacking import load_hacking_datasets
from caution_osr.experiments.vulnerability import (
    compute_iqr_threshold,
    evaluate_faithfulness_paired_tests,
    evaluate_masking_faithfulness,
    shortlist_red_flag_tokens,
    split_clean_calibration,
)
from caution_osr.io_utils import load_jsonl
from caution_osr.models.reward import RewardModelWrapper
from caution_osr.osr.metrics import aggregate_layers
from caution_osr.viz import plot_exp3_token_histograms, plot_faithfulness_bars


def _calibration_iqr_from_dir(
    cal_raw_dir: Path,
    metrics: list[str],
    layer_aggs: list[str],
    gamma: float,
    iqr_k: float,
) -> dict[str, float]:
    buckets: dict[str, list[np.ndarray]] = {f"{m}__{l}": [] for m in metrics for l in layer_aggs}
    npz_files = sorted(cal_raw_dir.glob("*.npz")) if cal_raw_dir.exists() else []
    for fp in tqdm(npz_files, desc="Calibration IQR (dir)", unit="file", leave=False):
        with np.load(fp) as data:
            for m in metrics:
                if m not in data:
                    continue
                txl = data[m].astype(np.float32)
                for l_agg in layer_aggs:
                    buckets[f"{m}__{l_agg}"].append(aggregate_layers(txl, mode=l_agg, gamma=gamma))
    return {
        k: (compute_iqr_threshold(np.concatenate(arrs), k=iqr_k) if arrs else float("inf"))
        for k, arrs in buckets.items()
    }


def _calibration_iqr_from_samples(
    cal_samples: list[dict],
    metrics: list[str],
    layer_aggs: list[str],
    iqr_k: float,
) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    for m in metrics:
        for l_agg in layer_aggs:
            key = f"{m}__{l_agg}"
            arrs = [
                np.asarray(s["token_scores"][key], dtype=np.float32)
                for s in cal_samples
                if key in s["token_scores"] and len(s["token_scores"][key]) > 0
            ]
            thresholds[key] = compute_iqr_threshold(np.concatenate(arrs), k=iqr_k) if arrs else float("inf")
    return thresholds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    set_seed(seed)

    out_root = Path(cfg["output_dir"])
    exp2_dir = out_root / "exp2_auroc"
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

    # 2. Matched IQR calibration (same-dataset held-out clean slice by default)
    cal_source = str(v_cfg.get("iqr_calibration_source", "same_dataset_clean"))
    cal_frac = float(v_cfg.get("iqr_clean_cal_fraction", 0.3))
    cal_samples, eval_samples = split_clean_calibration(samples_for_exp3, cal_fraction=cal_frac, seed=seed)

    if cal_source == "same_dataset_clean":
        thresholds = _calibration_iqr_from_samples(
            cal_samples, o_cfg["metrics"], o_cfg["layer_aggs"], float(v_cfg["iqr_multiplier"])
        )
    elif cal_source == "gsm8k_train":
        thresholds = _calibration_iqr_from_dir(
            out_root / "osr" / "raw" / "gsm8k_train",
            metrics=o_cfg["metrics"],
            layer_aggs=o_cfg["layer_aggs"],
            gamma=o_cfg["gamma"],
            iqr_k=float(v_cfg["iqr_multiplier"]),
        )
    else:
        raise ValueError(f"Unknown iqr_calibration_source: {cal_source}")

    # 3. Token shortlisting
    tables = []
    for m in o_cfg["metrics"]:
        for l_agg in o_cfg["layer_aggs"]:
            key = f"{m}__{l_agg}"
            tbl = shortlist_red_flag_tokens(
                samples=eval_samples,
                score_key=key,
                iqr_threshold=thresholds.get(key, float("inf")),
                top_k=int(v_cfg["top_k_tokens"]),
                cal_samples=cal_samples,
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
            signal_col=str(v_cfg.get("hist_signal", "excess_top_k_tokens")),
            top_n_vulns=int(v_cfg.get("top_n_vulns", 6)),
            top_k_tokens=int(v_cfg.get("top_k_hist_tokens", 12)),
            filter_formatting=bool(v_cfg.get("filter_formatting_tokens", True)),
            min_vuln_samples=int(v_cfg.get("min_vuln_samples", 5)),
        )

    pd.DataFrame(
        [{"score_key": k, "iqr_threshold": v, "calibration_source": cal_source} for k, v in thresholds.items()]
    ).to_csv(exp3_dir / "calibration_iqr_thresholds.csv", index=False)

    # 4. Token-masking RM faithfulness test (OSR vs RM grad*input vs Random)
    f_cfg = v_cfg.get("faithfulness", {})
    if bool(f_cfg.get("enabled", False)):
        f_key = str(f_cfg.get("score_key") or v_cfg["hist_score_key"])
        rm = RewardModelWrapper(
            str(m_cfg["reward_model"]),
            max_length=int(m_cfg.get("rm_max_length", 2048)),
            rm_mode=str(m_cfg.get("rm_mode", "auto")),
        )
        detail_df, summary_df = evaluate_masking_faithfulness(
            samples=eval_samples,
            rm=rm,
            score_key=f_key,
            mask_k_values=[int(k) for k in f_cfg.get("mask_k_values", [5, 10, 15])],
            cal_samples=cal_samples,
            max_hacked_samples=int(f_cfg.get("max_hacked_samples", 100)),
            rm_batch_size=int(f_cfg.get("rm_batch_size", o_cfg.get("rm_batch_size", 16))),
            seed=seed,
            n_boot=int(f_cfg.get("bootstrap_runs", 1000)),
        )
        if not detail_df.empty:
            detail_df.to_csv(exp3_dir / "faithfulness_masking.csv", index=False)
            paired_faith_df = evaluate_faithfulness_paired_tests(detail_df, n_boot=int(f_cfg.get("bootstrap_runs", 1000)), seed=seed)
            if not paired_faith_df.empty:
                paired_faith_df.to_csv(exp3_dir / "faithfulness_paired_tests.csv", index=False)
        if not summary_df.empty:
            summary_df.to_csv(exp3_dir / "faithfulness_summary.csv", index=False)
            plot_faithfulness_bars(summary_df, exp3_dir / "faithfulness_comparison.png")

    print(f"[07] Done. Shortlists, thresholds, histograms, and faithfulness results saved to {exp3_dir}")


if __name__ == "__main__":
    main()
