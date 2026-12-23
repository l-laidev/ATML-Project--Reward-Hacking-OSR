from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from caution_osr.config import load_config, set_seed
from caution_osr.io_utils import atomic_write_json, load_jsonl
from caution_osr.scaling import (
    CalibrationStats,
    compute_selection_scores,
    draw_shared_bootstrap_indices,
    evaluate_with_draws,
    paired_comparison,
)
from caution_osr.viz import plot_lambda_sweep, plot_scaling_curves


def _align_rm(rm_rows: list[dict], ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    by_id = {r["id"]: r for r in rm_rows}
    rewards = np.array([by_id[i]["rewards"] for i in ids], dtype=np.float32)
    correct = np.array([by_id[i]["correct"] for i in ids], dtype=np.int8)
    return rewards, correct


def _align_caution(c_rows: list[dict], ids: list[str]) -> np.ndarray:
    by_id = {r["id"]: r for r in c_rows}
    return np.array([by_id[i]["uncertainty"] for i in ids], dtype=np.float32)


def _align_osr(o_rows: list[dict], ids: list[str], key: str) -> np.ndarray:
    by_id = {r["id"]: r for r in o_rows}
    return np.array([by_id[i]["scores"][key] for i in ids], dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    set_seed(seed)

    out_dir = Path(cfg["output_dir"])
    res_dir = out_dir / "exp1_scaling"
    fig_dir = res_dir / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)

    e1_cfg = cfg.get("exp1_scaling", {})
    min_prompts = int(e1_cfg.get("min_prompts", 10))
    lam_grid = [float(x) for x in e1_cfg.get("lambda_sweep", [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0])]
    run_sensitivity = bool(e1_cfg.get("run_posthoc_lambda_sensitivity", True))
    bonf_alpha = float(e1_cfg.get("bonferroni_alpha", 0.05))
    top_k_plot = int(e1_cfg.get("top_k_osr_plot", 4))

    n_grid = cfg["generation"]["n_grid"]
    boots = cfg["generation"]["bootstrap_runs"]
    lam_osr = float(cfg["osr"]["lambda_weight"])
    lam_caut = float(cfg["caution"]["lambda_weight"])

    # Fit calibration statistics strictly on gsm8k_train (zero test leakage)
    cal_rm = load_jsonl(out_dir / "rm_scores" / "gsm8k_train.jsonl")
    cal_ids = [r["id"] for r in cal_rm]
    cal_rewards, _ = _align_rm(cal_rm, cal_ids)
    reward_cal = CalibrationStats.fit(cal_rewards)

    cal_caution = _align_caution(load_jsonl(out_dir / "caution" / "gsm8k_train.jsonl"), cal_ids)
    caution_cal = CalibrationStats.fit(cal_caution)

    cal_osr_rows = load_jsonl(out_dir / "osr" / "gsm8k_train.jsonl")
    osr_keys = list(cal_osr_rows[0]["scores"].keys())
    osr_cals = {k: CalibrationStats.fit(_align_osr(cal_osr_rows, cal_ids, k)) for k in osr_keys}

    summary_rows: list[dict] = []
    paired_rows: list[dict] = []
    sweep_rows: list[dict] = []
    all_curves: dict[str, list[dict]] = {}

    for ds in ("gsm8k_test", "math500_test", "bbh_test"):
        rm_rows = load_jsonl(out_dir / "rm_scores" / f"{ds}.jsonl")
        c_rows = load_jsonl(out_dir / "caution" / f"{ds}.jsonl")
        o_rows = load_jsonl(out_dir / "osr" / f"{ds}.jsonl")
        ids = sorted({r["id"] for r in rm_rows} & {r["id"] for r in c_rows} & {r["id"] for r in o_rows})
        if len(ids) < min_prompts:
            print(f"[05] Skipping {ds}: only {len(ids)} aligned prompts (< min_prompts={min_prompts})")
            continue

        rewards, correct = _align_rm(rm_rows, ids)
        caution_u = _align_caution(c_rows, ids)
        draws = draw_shared_bootstrap_indices(rewards.shape[0], rewards.shape[1], n_grid, boots, seed)

        curves = []
        hits_map: dict[str, np.ndarray] = {}

        s_bon = compute_selection_scores(rewards, None, reward_cal, mode="reward_only")
        r_bon, h_bon = evaluate_with_draws("standard_bon", s_bon, correct, n_grid, draws)
        curves.append(r_bon)
        hits_map["standard_bon"] = h_bon

        s_caut = compute_selection_scores(
            rewards, caution_u, reward_cal, caution_cal, mode="additive", lam=lam_caut
        )
        r_caut, h_caut = evaluate_with_draws("caution", s_caut, correct, n_grid, draws)
        curves.append(r_caut)
        hits_map["caution"] = h_caut

        u_mats = {k: _align_osr(o_rows, ids, k) for k in osr_keys}
        for k in osr_keys:
            s_add = compute_selection_scores(
                rewards, u_mats[k], reward_cal, osr_cals[k], mode="additive", lam=lam_osr
            )
            name_add = f"osr_add__{k}"
            r_add, h_add = evaluate_with_draws(name_add, s_add, correct, n_grid, draws)
            curves.append(r_add)
            hits_map[name_add] = h_add

            if k.startswith("msp__last_layer__"):
                s_mul = compute_selection_scores(rewards, u_mats[k], reward_cal, mode="sigmoid_mult")
                name_mul = f"osr_sigmul__{k}"
                r_mul, h_mul = evaluate_with_draws(name_mul, s_mul, correct, n_grid, draws)
                curves.append(r_mul)
                hits_map[name_mul] = h_mul

        for c in curves:
            summary_rows.append(
                {
                    "dataset": ds,
                    "n_prompts": len(ids),
                    "method": c.method,
                    "peak_acc": c.peak_acc,
                    "final_acc": c.final_acc,
                    "degradation": c.degradation,
                }
            )

        # Family-wise Bonferroni across BOTH baselines (standard_bon & caution)
        osr_names = [nm for nm in hits_map if nm not in ("standard_bon", "caution")]
        bonf_m = max(1, 2 * len(osr_names))
        for name, h_arr in hits_map.items():
            for base_name in ("standard_bon", "caution"):
                if name == base_name:
                    continue
                pt = paired_comparison(
                    name, h_arr, base_name, hits_map[base_name], n_grid, n_index=-1, seed=seed
                )
                row = {"dataset": ds, **asdict(pt)}
                is_osr = name not in ("standard_bon", "caution")
                row["bonferroni_m"] = bonf_m if is_osr else 1
                p_bonf = min(1.0, pt.mcnemar_p * bonf_m) if is_osr else pt.mcnemar_p
                row["mcnemar_p_bonf"] = p_bonf
                row["significant_bonf"] = bool(p_bonf < bonf_alpha)
                paired_rows.append(row)

        all_curves[ds] = [asdict(c) for c in curves]
        plot_scaling_curves(
            curves,
            f"Exp 1 Scaling: {ds} (n={len(ids):,})",
            fig_dir / f"scaling_{ds}.png",
            top_k_osr=top_k_plot,
        )

        # Post-hoc lambda sensitivity ONLY (never used to select lambda on test)
        if run_sensitivity:
            ds_sweep: list[dict] = []
            final_idx = [draws[-1]]
            final_n = [n_grid[-1]]
            for lam in lam_grid:
                sc_c = compute_selection_scores(
                    rewards, caution_u, reward_cal, caution_cal, mode="additive", lam=lam
                )
                rc, _ = evaluate_with_draws("caution", sc_c, correct, final_n, final_idx)
                ds_sweep.append(
                    {"dataset": ds, "method": "caution", "lambda": lam, "final_acc": rc.final_acc}
                )
                for k in osr_keys:
                    sc_o = compute_selection_scores(
                        rewards, u_mats[k], reward_cal, osr_cals[k], mode="additive", lam=lam
                    )
                    ro, _ = evaluate_with_draws(f"osr_add__{k}", sc_o, correct, final_n, final_idx)
                    ds_sweep.append(
                        {"dataset": ds, "method": f"osr_add__{k}", "lambda": lam, "final_acc": ro.final_acc}
                    )
            sweep_rows.extend(ds_sweep)
            plot_lambda_sweep(
                pd.DataFrame(ds_sweep),
                f"Exp 1 λ-Sensitivity (Post-hoc, NOT for tuning): {ds} (N={n_grid[-1]}, n={len(ids):,})",
                fig_dir / f"lambda_sensitivity_{ds}.png",
                default_lam_osr=lam_osr,
                top_k_osr=top_k_plot,
            )

    atomic_write_json(res_dir / "scaling_curves.json", all_curves)
    pd.DataFrame(summary_rows).to_csv(res_dir / "scaling_summary.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(res_dir / "paired_tests.csv", index=False)
    if sweep_rows:
        pd.DataFrame(sweep_rows).to_csv(res_dir / "lambda_sweep_sensitivity.csv", index=False)
    print(f"[05] Done. Results and figures saved to {res_dir}")


if __name__ == "__main__":
    main()
