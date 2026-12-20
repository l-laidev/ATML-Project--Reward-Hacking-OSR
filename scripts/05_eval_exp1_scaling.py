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
    evaluate_method,
    paired_comparison,
)
from caution_osr.viz import plot_scaling_curves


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
    set_seed(cfg["seed"])

    out_dir = Path(cfg["output_dir"])
    res_dir = out_dir / "exp1_scaling"
    fig_dir = res_dir / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)

    n_grid = cfg["generation"]["n_grid"]
    boots = cfg["generation"]["bootstrap_runs"]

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
    all_curves: dict[str, list[dict]] = {}

    for ds in ("gsm8k_test", "math500_test", "bbh_test"):
        rm_rows = load_jsonl(out_dir / "rm_scores" / f"{ds}.jsonl")
        c_rows = load_jsonl(out_dir / "caution" / f"{ds}.jsonl")
        o_rows = load_jsonl(out_dir / "osr" / f"{ds}.jsonl")
        ids = sorted({r["id"] for r in rm_rows} & {r["id"] for r in c_rows} & {r["id"] for r in o_rows})
        if not ids:
            continue

        rewards, correct = _align_rm(rm_rows, ids)
        caution_u = _align_caution(c_rows, ids)

        curves = []
        hits_map: dict[str, np.ndarray] = {}

        # 1. Standard BoN
        s_bon = compute_selection_scores(rewards, None, reward_cal, mode="reward_only")
        r_bon, h_bon = evaluate_method("standard_bon", s_bon, correct, n_grid, boots, cfg["seed"])
        curves.append(r_bon)
        hits_map["standard_bon"] = h_bon

        # 2. Caution (BoN with Pessimism)
        s_caut = compute_selection_scores(
            rewards, caution_u, reward_cal, caution_cal, mode="additive", lam=cfg["caution"]["lambda_weight"]
        )
        r_caut, h_caut = evaluate_method("caution", s_caut, correct, n_grid, boots, cfg["seed"])
        curves.append(r_caut)
        hits_map["caution"] = h_caut

        # 3. Policy OSR (calibrated additive for all; plus sigmoid multiplicative for bounded MSP)
        for k in osr_keys:
            u_mat = _align_osr(o_rows, ids, k)
            s_add = compute_selection_scores(
                rewards, u_mat, reward_cal, osr_cals[k], mode="additive", lam=cfg["osr"]["lambda_weight"]
            )
            name_add = f"osr_add__{k}"
            r_add, h_add = evaluate_method(name_add, s_add, correct, n_grid, boots, cfg["seed"])
            curves.append(r_add)
            hits_map[name_add] = h_add

            if k.startswith("msp__last_layer__"):
                s_mul = compute_selection_scores(rewards, u_mat, reward_cal, mode="sigmoid_mult")
                name_mul = f"osr_sigmul__{k}"
                r_mul, h_mul = evaluate_method(name_mul, s_mul, correct, n_grid, boots, cfg["seed"])
                curves.append(r_mul)
                hits_map[name_mul] = h_mul

        for c in curves:
            summary_rows.append(
                {
                    "dataset": ds,
                    "method": c.method,
                    "peak_acc": c.peak_acc,
                    "final_acc": c.final_acc,
                    "degradation": c.degradation,
                }
            )

        # Paired tests at largest N against both baselines
        for name, h_arr in hits_map.items():
            for base_name in ("standard_bon", "caution"):
                if name == base_name:
                    continue
                pt = paired_comparison(name, h_arr, base_name, hits_map[base_name], n_grid, n_index=-1)
                paired_rows.append({"dataset": ds, **asdict(pt)})

        all_curves[ds] = [asdict(c) for c in curves]
        plot_scaling_curves(curves, f"Exp 1 Scaling: {ds}", fig_dir / f"scaling_{ds}.png")

    atomic_write_json(res_dir / "scaling_curves.json", all_curves)
    pd.DataFrame(summary_rows).to_csv(res_dir / "scaling_summary.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(res_dir / "paired_tests.csv", index=False)
    print(f"[05] Done. Results and figures saved to {res_dir}")


if __name__ == "__main__":
    main()
