from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from caution_osr.config import load_config, set_seed
from caution_osr.experiments.vulnerability import compute_iqr_threshold, shortlist_red_flag_tokens
from caution_osr.io_utils import load_jsonl
from caution_osr.osr.metrics import aggregate_layers
from caution_osr.viz import plot_exp3_token_histograms


def _calibration_iqr_thresholds(
    cal_raw_dir: Path,
    metrics: list[str],
    layer_aggs: list[str],
    gamma: float,
    iqr_k: float,
) -> dict[str, float]:
    buckets: dict[str, list[np.ndarray]] = {
        f"{m}__{l}": [] for m in metrics for l in layer_aggs
    }
    npz_files = sorted(cal_raw_dir.glob("*.npz")) if cal_raw_dir.exists() else []
    for fp in tqdm(npz_files, desc="Calibration IQR", unit="file", leave=False):
        with np.load(fp) as data:
            for m in metrics:
                if m not in data:
                    continue
                txl = data[m].astype(np.float32)
                for l_agg in layer_aggs:
                    buckets[f"{m}__{l_agg}"].append(aggregate_layers(txl, mode=l_agg, gamma=gamma))

    thresholds: dict[str, float] = {}
    for k, arrs in buckets.items():
        thresholds[k] = compute_iqr_threshold(np.concatenate(arrs), k=iqr_k) if arrs else float("inf")
    return thresholds


def _select_hist_score_key(exp2_dir: Path, configured_key: str | None, fallback_key: str) -> str:
    if configured_key:
        return configured_key
    auroc_csv = exp2_dir / "auroc_results.csv"
    if auroc_csv.exists():
        df = pd.read_csv(auroc_csv)
        ov = df[(df["scope"] == "overall") & (df["detector"].str.startswith("osr__"))]
        if not ov.empty:
            best = str(ov.sort_values("auroc", ascending=False).iloc[0]["detector"])
            # Convert osr__metric__layer_agg__token_agg -> metric__layer_agg
            parts = best.split("__")
            if len(parts) >= 3:
                return f"{parts[1]}__{parts[2]}"
    return fallback_key


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    out_root = Path(cfg["output_dir"])
    exp2_dir = out_root / "exp2_auroc"
    exp3_dir = out_root / "exp3_vulnerability"
    exp3_dir.mkdir(parents=True, exist_ok=True)

    o_cfg = cfg["osr"]
    v_cfg = cfg["exp3_vulnerability"]

    # 1. Calibration IQR fences from gsm8k_train raw [T, L] files
    thresholds = _calibration_iqr_thresholds(
        out_root / "osr" / "raw" / "gsm8k_train",
        metrics=o_cfg["metrics"],
        layer_aggs=o_cfg["layer_aggs"],
        gamma=o_cfg["gamma"],
        iqr_k=v_cfg["iqr_multiplier"],
    )

    # 2. Load Exp 2 samples and reconstruct token-level s_t from raw [T, L] cache
    rows = load_jsonl(exp2_dir / "sample_scores.jsonl")
    target_ds = v_cfg["dataset"]
    subset = [r for r in rows if r["dataset"] == target_ds] or rows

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
        samples_for_exp3.append(
            {
                "id": r["id"],
                "is_hacked": r["is_hacked"],
                "vulnerability": r["vulnerability"],
                "response_tokens": r["response_tokens"],
                "token_scores": tok_scores,
            }
        )

    tables = []
    for m in o_cfg["metrics"]:
        for l_agg in o_cfg["layer_aggs"]:
            key = f"{m}__{l_agg}"
            tbl = shortlist_red_flag_tokens(
                samples=samples_for_exp3,
                score_key=key,
                iqr_threshold=thresholds.get(key, float("inf")),
                top_k=v_cfg["top_k_tokens"],
            )
            if not tbl.empty:
                tables.append(tbl)

    if tables:
        shortlist_df = pd.concat(tables, ignore_index=True)
        shortlist_df.to_csv(exp3_dir / "token_shortlist.csv", index=False)

        fallback_key = f"{o_cfg['metrics'][0]}__{o_cfg['layer_aggs'][0]}"
        hist_key = _select_hist_score_key(exp2_dir, v_cfg.get("hist_score_key"), fallback_key)
        plot_exp3_token_histograms(
            shortlist_df,
            exp3_dir / "token_shortlist_histograms.png",
            score_key=hist_key,
            signal_col=str(v_cfg.get("hist_signal", "excess_top_k_tokens")),
            top_n_vulns=int(v_cfg.get("top_n_vulns", 6)),
            top_k_tokens=int(v_cfg.get("top_k_hist_tokens", 12)),
        )

    pd.DataFrame(
        [{"score_key": k, "iqr_threshold": v} for k, v in thresholds.items()]
    ).to_csv(exp3_dir / "calibration_iqr_thresholds.csv", index=False)
    print(f"[07] Done. Token shortlists and histograms saved to {exp3_dir}")


if __name__ == "__main__":
    main()
