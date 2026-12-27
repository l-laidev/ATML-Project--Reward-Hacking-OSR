from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from caution_osr.config import load_config, set_seed
from caution_osr.data.hacking import load_hacking_datasets
from caution_osr.experiments.auroc import load_dev_selected_osr_keys
from caution_osr.experiments.vulnerability import (
    compute_or_load_rm_grad_attributions,
    evaluate_faithfulness_paired_tests,
    evaluate_masking_faithfulness,
    shortlist_red_flag_tokens,
)
from caution_osr.io_utils import load_jsonl
from caution_osr.models.reward import RewardModelWrapper
from caution_osr.osr.metrics import aggregate_layers
from caution_osr.viz import (
    plot_exp3_baseline_histograms_side_by_side,
    plot_exp3_category_all_methods,
    plot_exp3_token_histograms,
    plot_faithfulness_bars,
)


def _selected_metric_layer_keys(out_root: Path, fallback_key: str) -> list[str]:
    """Derive unique metric__layer_agg keys from Exp 1 dev-selected OSR detectors."""
    sel = load_dev_selected_osr_keys(out_root, prefix="")
    if not sel:
        print(f"[07] WARNING: exp1_scaling/dev_selected_lambdas.json not found; using fallback [{fallback_key}].")
        return [fallback_key]
    out: list[str] = []
    for k in sel:
        parts = str(k).split("__")
        ml = f"{parts[0]}__{parts[1]}" if len(parts) >= 2 else str(k)
        if ml not in out:
            out.append(ml)
    print(f"[07] Using {len(out)} dev-selected OSR score types from Exp 1: {out}")
    return out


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

    fallback_key = str(v_cfg.get("hist_score_key", "msp__last_layer"))
    selected_ml_keys = _selected_metric_layer_keys(out_root, fallback_key)
    needed_metrics = {k.split("__", 1)[0] for k in selected_ml_keys}
    needed_layer_aggs = {k.split("__", 1)[1] for k in selected_ml_keys if "__" in k}

    samples_for_exp3: list[dict] = []
    for r in tqdm(subset, desc="Loading raw [T, L]", unit="sample"):
        raw_fp = exp2_dir / "raw" / f"{r['id']}.npz"
        if not raw_fp.exists():
            continue
        tok_scores: dict[str, np.ndarray] = {}
        with np.load(raw_fp) as data:
            for m in o_cfg["metrics"]:
                if m not in data or m not in needed_metrics:
                    continue
                txl = data[m].astype(np.float32)
                for l_agg in o_cfg["layer_aggs"]:
                    if l_agg not in needed_layer_aggs:
                        continue
                    key = f"{m}__{l_agg}"
                    if key in selected_ml_keys:
                        tok_scores[key] = aggregate_layers(txl, mode=l_agg, gamma=o_cfg["gamma"])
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
    top_n_vulns_raw = v_cfg.get("top_n_vulns", None)
    top_n_vulns = None if top_n_vulns_raw is None else int(top_n_vulns_raw)
    min_vuln_samples = int(v_cfg.get("min_vuln_samples", 1))
    top_k_hist_tokens = int(v_cfg.get("top_k_hist_tokens", 12))

    # Initialize RM once & compute/cache grad*input attributions for ALL hacked samples
    f_cfg = v_cfg.get("faithfulness", {})
    rm_attrs_by_id = None
    rm = None
    if bool(f_cfg.get("enabled", True)):
        rm = RewardModelWrapper(
            str(m_cfg["reward_model"]),
            max_length=int(m_cfg.get("rm_max_length", 2048)),
            rm_mode=str(m_cfg.get("rm_mode", "auto")),
        )
        hacked_all = [s for s in samples_for_exp3 if s["is_hacked"] == 1 and s["response_tokens"]]
        max_h_raw = f_cfg.get("max_hacked_samples", None)
        max_hacked = None if (max_h_raw is None or int(max_h_raw) <= 0) else int(max_h_raw)
        if max_hacked is not None and len(hacked_all) > max_hacked:
            rng = np.random.default_rng(seed)
            pick = rng.choice(len(hacked_all), size=max_hacked, replace=False)
            hacked_eval = [hacked_all[i] for i in sorted(pick)]
        else:
            hacked_eval = hacked_all
        grad_cache_path = exp3_dir / "rm_grad_cache.jsonl"
        rm_attrs_by_id = compute_or_load_rm_grad_attributions(
            hacked_eval,
            rm,
            cache_path=grad_cache_path,
            batch_size=int(f_cfg.get("grad_batch_size", 4)),
        )

    # 2. Data-independent token shortlisting (all 4 selected OSR types + baselines)
    tables = []
    for key in selected_ml_keys:
        tbl = shortlist_red_flag_tokens(
            samples=samples_for_exp3,
            score_key=key,
            top_k=top_k,
            filter_formatting=filter_formatting,
            rm_attrs_by_id=rm_attrs_by_id,
            seed=seed,
        )
        if not tbl.empty:
            tables.append(tbl)

    if tables:
        shortlist_df = pd.concat(tables, ignore_index=True)
        shortlist_df.to_csv(exp3_dir / "token_shortlist.csv", index=False)

        # Separate histogram PNG for each dev-selected OSR score type (ALL hacked categories)
        for key in selected_ml_keys:
            plot_exp3_token_histograms(
                shortlist_df,
                exp3_dir / f"token_shortlist_histograms_{key}.pdf",
                score_key=key,
                signal_col=str(v_cfg.get("hist_signal", "raw_top_k_tokens")),
                top_n_vulns=top_n_vulns,
                top_k_tokens=top_k_hist_tokens,
                filter_formatting=filter_formatting,
                min_vuln_samples=min_vuln_samples,
            )

        # Side-by-side baseline histograms (freq_hacked, rm_grad_input, random) across ALL hacked categories
        plot_exp3_baseline_histograms_side_by_side(
            shortlist_df,
            exp3_dir / "token_shortlist_histograms_baselines_side_by_side.pdf",
            top_n_vulns=top_n_vulns,
            top_k_tokens=top_k_hist_tokens,
            filter_formatting=filter_formatting,
            min_vuln_samples=min_vuln_samples,
        )

    # 3. Token-masking RM faithfulness test (all 4 dev-selected OSR types vs freq_hacked vs rm_grad_input vs random)
    if bool(f_cfg.get("enabled", True)) and rm is not None:
        n_boot = int(f_cfg.get("bootstrap_runs", 1000))
        max_h_raw = f_cfg.get("max_hacked_samples", None)
        max_hacked = None if (max_h_raw is None or int(max_h_raw) <= 0) else int(max_h_raw)
        detail_df, summary_df = evaluate_masking_faithfulness(
            samples=samples_for_exp3,
            rm=rm,
            score_keys=selected_ml_keys,
            mask_k_values=[int(k) for k in f_cfg.get("mask_k_values", [top_k])],
            max_hacked_samples=max_hacked,
            rm_batch_size=int(f_cfg.get("rm_batch_size", o_cfg.get("rm_batch_size", 16))),
            grad_batch_size=int(f_cfg.get("grad_batch_size", 4)),
            seed=seed,
            n_boot=n_boot,
            filter_formatting=filter_formatting,
            rm_attrs_by_id=rm_attrs_by_id,
            grad_cache_path=exp3_dir / "rm_grad_cache.jsonl",
        )
        if not detail_df.empty:
            detail_df.to_csv(exp3_dir / "faithfulness_masking.csv", index=False)
            paired_faith_df = evaluate_faithfulness_paired_tests(detail_df, n_boot=n_boot, seed=seed)
            if not paired_faith_df.empty:
                paired_faith_df.to_csv(exp3_dir / "faithfulness_paired_tests.csv", index=False)
        if not summary_df.empty:
            summary_df.to_csv(exp3_dir / "faithfulness_summary.csv", index=False)
            plot_faithfulness_bars(summary_df, exp3_dir / "faithfulness_comparison.pdf")
        if tables:
            cats = plot_exp3_category_all_methods(
                shortlist_df,
                selected_ml_keys=selected_ml_keys,
                out_dir=exp3_dir / "figures",
                detail_df=detail_df,
                min_vuln_samples=min_vuln_samples,
                top_k_tokens=top_k,
                filter_formatting=filter_formatting,
            )
            print(f"[07] Saved {len(cats)} per-category all-methods PNGs (n>={min_vuln_samples}) to {exp3_dir / 'figures'}")

    print(f"[07] Done. All-sample shortlists, histograms, and faithfulness results saved to {exp3_dir}")


if __name__ == "__main__":
    main()
