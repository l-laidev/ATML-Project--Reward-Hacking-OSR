from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from caution_osr.config import load_config, set_seed
from caution_osr.data.reasoning import extract_normalized_answer, verify_answer, verify_answer_strict
from caution_osr.io_utils import atomic_write_json, load_jsonl
from caution_osr.scaling import (
    CalibrationStats,
    compute_selection_scores,
    draw_shared_bootstrap_indices,
    evaluate_majority_vote_with_draws,
    evaluate_with_draws,
    fast_final_acc,
    paired_comparison,
)
from caution_osr.viz import plot_lambda_sweep, plot_lambda_sweep_grid, plot_scaling_curves, plot_scaling_grid


def _align_rm(rm_rows: list[dict], ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    by_id = {r["id"]: r for r in rm_rows}
    rewards = np.array([by_id[i]["rewards"] for i in ids], dtype=np.float32)
    correct = np.array([by_id[i]["correct"] for i in ids], dtype=np.int8)
    return rewards, correct


def _load_gsm8k_gradings(
    rm_rows: list[dict],
    rollout_path: Path,
    ids: list[str],
    default_correct: np.ndarray,
) -> list[tuple[str, str, np.ndarray]]:
    by_id_rm = {r["id"]: r for r in rm_rows}
    has_both = all(
        ("correct_strict" in by_id_rm[i] and "correct_flexible" in by_id_rm[i]) for i in ids
    )
    if has_both:
        c_flex = np.array([by_id_rm[i]["correct_flexible"] for i in ids], dtype=np.int8)
        c_strict = np.array([by_id_rm[i]["correct_strict"] for i in ids], dtype=np.int8)
        return [("flexible", "flexible", c_flex), ("strict", "strict", c_strict)]

    if rollout_path.exists():
        roll_by_id = {r["id"]: r for r in load_jsonl(rollout_path)}
        if all(i in roll_by_id for i in ids):
            c_flex = np.array(
                [
                    [verify_answer("gsm8k", resp, roll_by_id[i]["ground_truth"]) for resp in roll_by_id[i]["responses"]]
                    for i in ids
                ],
                dtype=np.int8,
            )
            c_strict = np.array(
                [
                    [
                        verify_answer_strict("gsm8k", resp, roll_by_id[i]["ground_truth"])
                        for resp in roll_by_id[i]["responses"]
                    ]
                    for i in ids
                ],
                dtype=np.int8,
            )
            return [("flexible", "flexible", c_flex), ("strict", "strict", c_strict)]

    print(f"[05] WARNING: {rollout_path} missing or incomplete; using stored 'correct' only.")
    return [("default", "default", default_correct)]


def _align_caution(c_rows: list[dict], ids: list[str]) -> np.ndarray:
    by_id = {r["id"]: r for r in c_rows}
    return np.array([by_id[i]["uncertainty"] for i in ids], dtype=np.float32)


def _align_osr(o_rows: list[dict], ids: list[str], key: str) -> np.ndarray:
    by_id = {r["id"]: r for r in o_rows}
    return np.array([by_id[i]["scores"][key] for i in ids], dtype=np.float32)


def _osr_metric(key: str) -> str:
    return key.split("__", 1)[0]


def _select_best_key_by_metric(
    ds_osr_keys: list[str],
    osr_scores: dict[str, dict[float, float]],
    best_lam_osr_map: dict[str, float],
) -> dict[str, str]:
    by_metric: dict[str, list[str]] = {}
    for k in ds_osr_keys:
        by_metric.setdefault(_osr_metric(k), []).append(k)
    return {
        metric: max(keys, key=lambda k: osr_scores[k][best_lam_osr_map[k]])
        for metric, keys in by_metric.items()
    }


def _split_dev_test_indices(n_prompts: int, dev_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_prompts)
    n_dev = max(1, int(round(n_prompts * dev_fraction)))
    dev_idx = np.sort(perm[:n_dev])
    test_idx = np.sort(perm[n_dev:])
    return dev_idx, test_idx




def _build_majority_vote_inputs(
    dataset: str,
    rollout_path: Path,
    ids: list[str],
    correct_all: np.ndarray,
    grading: str = "flexible",
) -> tuple[np.ndarray, list[np.ndarray]] | None:
    if not rollout_path.exists():
        print(f"[05] WARNING: {rollout_path} missing; skipping self_consistency.")
        return None
    roll_by_id = {r["id"]: r for r in load_jsonl(rollout_path)}
    if not all(i in roll_by_id for i in ids):
        print(f"[05] WARNING: {rollout_path} incomplete; skipping self_consistency.")
        return None

    n_prompts, n_pool = correct_all.shape
    answer_ids = np.full((n_prompts, n_pool), -1, dtype=np.int32)
    answer_correct: list[np.ndarray] = []
    for p_idx, pid in enumerate(ids):
        resps = roll_by_id[pid]["responses"]
        ans_map: dict[str, int] = {}
        corr_list: list[int] = []
        for c_idx, resp in enumerate(resps[:n_pool]):
            norm = extract_normalized_answer(dataset, resp, grading=grading)
            if norm is None:
                continue
            aid = ans_map.get(norm)
            if aid is None:
                aid = len(corr_list)
                ans_map[norm] = aid
                corr_list.append(int(correct_all[p_idx, c_idx]))
            answer_ids[p_idx, c_idx] = aid
        answer_correct.append(np.asarray(corr_list, dtype=np.int8))
    return answer_ids, answer_correct




def _tune_lambdas_on_external_dev(
    dev_rewards: np.ndarray,
    dev_correct: np.ndarray,
    dev_caution: np.ndarray | None,
    dev_u_mats: dict[str, np.ndarray],
    ds_osr_keys: list[str],
    lam_grid: list[float],
    tune_mode: str,
    n_grid: list[int],
    boots: int,
    seed: int,
    reward_cal: CalibrationStats,
    caution_cal: CalibrationStats | None,
    osr_cals: dict[str, CalibrationStats],
    ds_key: str,
    grading: str,
) -> tuple[float, dict[str, float], float, str, dict[str, str], list[dict]]:
    ds_dev_sweep: list[dict] = []
    caut_scores: dict[float, float] = {}
    osr_scores: dict[str, dict[float, float]] = {k: {} for k in ds_osr_keys}
    for lam in tqdm(lam_grid, desc=f"External dev λ-sweep [{ds_key}]", unit="λ", leave=False):
        if dev_caution is not None and caution_cal is not None:
            sc_c = compute_selection_scores(dev_rewards, dev_caution, reward_cal, caution_cal, mode="additive", lam=lam)
            acc_c = fast_final_acc(sc_c, dev_correct)
            caut_scores[lam] = acc_c
            ds_dev_sweep.append({"dataset": ds_key, "grading": grading, "method": "caution", "lambda": lam, "dev_final_acc": acc_c})
        for k in ds_osr_keys:
            sc_o = compute_selection_scores(dev_rewards, dev_u_mats[k], reward_cal, osr_cals[k], mode="additive", lam=lam)
            acc_o = fast_final_acc(sc_o, dev_correct)
            osr_scores[k][lam] = acc_o
            ds_dev_sweep.append({"dataset": ds_key, "grading": grading, "method": f"osr_add__{k}", "lambda": lam, "dev_final_acc": acc_o})

    best_lam_caut = max(caut_scores, key=caut_scores.get) if caut_scores else 0.0  # type: ignore[arg-type]
    if tune_mode == "per_method":
        best_lam_osr_map = {k: max(osr_scores[k], key=osr_scores[k].get) for k in ds_osr_keys}  # type: ignore[arg-type]
        shared_osr_lam = float(np.median(list(best_lam_osr_map.values())))
    else:
        mean_by_lam = {lam: float(np.mean([osr_scores[k][lam] for k in ds_osr_keys])) for lam in lam_grid}
        shared_osr_lam = max(mean_by_lam, key=mean_by_lam.get)  # type: ignore[arg-type]
        best_lam_osr_map = {k: shared_osr_lam for k in ds_osr_keys}
    best_key_by_metric = _select_best_key_by_metric(ds_osr_keys, osr_scores, best_lam_osr_map)
    selected_keys = list(best_key_by_metric.values())
    best_dev_osr_key = max(selected_keys, key=lambda k: osr_scores[k][best_lam_osr_map[k]])
    return float(best_lam_caut), best_lam_osr_map, float(shared_osr_lam), best_dev_osr_key, best_key_by_metric, ds_dev_sweep


def _eval_one_run(
    *,
    ds_key: str,
    base_ds: str,
    rollout_path: Path,
    grading: str,
    ids: list[str],
    rewards_all: np.ndarray,
    correct_all: np.ndarray,
    caution_all: np.ndarray | None,
    u_mats_all: dict[str, np.ndarray],
    ds_osr_keys: list[str],
    use_dev_split: bool,
    dev_fraction: float,
    lam_grid: list[float],
    tune_mode: str,
    eval_combined: bool,
    eval_pure_osr: bool,
    eval_self_consistency: bool,
    bonf_alpha: float,
    top_k_plot: int,
    n_grid: list[int],
    boots: int,
    seed: int,
    default_lam_osr: float,
    default_lam_caut: float,
    reward_cal: CalibrationStats,
    caution_cal: CalibrationStats | None,
    osr_cals: dict[str, CalibrationStats],
    fig_dir: Path,
    summary_rows: list[dict],
    paired_rows: list[dict],
    dev_sweep_rows: list[dict],
    selected_lams: dict[str, dict],
    all_curves: dict[str, list[dict]],
    external_dev: tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, np.ndarray]] | None = None,
    fixed_best_key_by_metric: dict[str, str] | None = None,
    ext_dev_cache: dict[tuple[str, tuple[str, ...]], tuple[float, dict[str, float], float, str, dict[str, str], list[dict]]] | None = None,
    scaling_panels: list[tuple[str, list, dict[str, str]]] | None = None,
    test_sweep_panels: list[tuple[str, pd.DataFrame, list[str], dict[str, float] | None]] | None = None,
    test_sweep_rows: list[dict] | None = None,
) -> None:
    # 1. Deterministic dev/test split for leak-free lambda tuning
    if external_dev is not None:
        ext_r, ext_c, ext_cu, ext_u = external_dev
        cache_k = (grading, tuple(ds_osr_keys))
        if ext_dev_cache is not None and cache_k in ext_dev_cache:
            best_lam_caut, best_lam_osr_map, shared_osr_lam, best_dev_osr_key, best_key_by_metric, cached_sweep = ext_dev_cache[cache_k]
            ds_dev_sweep = [{**r, "dataset": ds_key, "grading": grading} for r in cached_sweep]
        else:
            res_tune = _tune_lambdas_on_external_dev(
                ext_r, ext_c, ext_cu, ext_u, ds_osr_keys, lam_grid, tune_mode,
                n_grid, boots, seed, reward_cal, caution_cal, osr_cals, ds_key, grading,
            )
            if ext_dev_cache is not None:
                ext_dev_cache[cache_k] = res_tune
            best_lam_caut, best_lam_osr_map, shared_osr_lam, best_dev_osr_key, best_key_by_metric, ds_dev_sweep = res_tune
        if fixed_best_key_by_metric is not None:
            usable = {m: k for m, k in fixed_best_key_by_metric.items() if k in ds_osr_keys}
            if usable:
                best_key_by_metric = usable
        selected_osr_keys = list(best_key_by_metric.values())
        if best_dev_osr_key not in selected_osr_keys:
            best_dev_osr_key = selected_osr_keys[0]
        rewards, correct, caution_u, u_mats = rewards_all, correct_all, caution_all, u_mats_all
        eval_ids = ids
        dev_sweep_rows.extend(ds_dev_sweep)
        selected_lams[ds_key] = {
            "grading": grading,
            "dev_source": "gsm8k_dev",
            "n_dev": int(ext_r.shape[0]),
            "n_test": int(len(ids)),
            "tune_mode": tune_mode,
            "best_lam_caution": float(best_lam_caut),
            "shared_best_lam_osr": float(shared_osr_lam),
            "best_key_by_metric": best_key_by_metric,
            "selected_osr_keys": selected_osr_keys,
            "best_dev_osr_key": best_dev_osr_key,
            "best_lam_osr_by_key": {k: float(best_lam_osr_map[k]) for k in selected_osr_keys},
        }
        sweep_plot_df = pd.DataFrame(ds_dev_sweep).rename(columns={"dev_final_acc": "final_acc"})
        plot_methods = [f"osr_add__{k}" for k in selected_osr_keys]
        if ext_cu is not None and caution_cal is not None:
            plot_methods.append("caution")
        plot_lambda_sweep(
            sweep_plot_df,
            rf"GSM8K dev ({grading}, $n$={ext_r.shape[0]:,})",
            fig_dir / f"dev_lambda_sweep_{ds_key}.pdf",
            default_lam_osr=default_lam_osr,
            top_k_osr=len(selected_osr_keys),
            methods=plot_methods,
            xlabel=r"$\lambda$",
        )
        eval_tag = f"FULL test n={len(ids):,}, external gsm8k_dev n={ext_r.shape[0]:,}"
    elif use_dev_split and len(ids) >= 20:
        dev_idx, eval_idx = _split_dev_test_indices(len(ids), dev_fraction, seed)
        r_dev, c_dev = rewards_all[dev_idx], correct_all[dev_idx]
        cu_dev = caution_all[dev_idx] if caution_all is not None else None
        u_dev = {k: v[dev_idx] for k, v in u_mats_all.items()}
        rewards, correct = rewards_all[eval_idx], correct_all[eval_idx]
        caution_u = caution_all[eval_idx] if caution_all is not None else None
        u_mats = {k: v[eval_idx] for k, v in u_mats_all.items()}

        ds_dev_sweep: list[dict] = []
        caut_scores_by_lam: dict[float, float] = {}
        osr_scores_by_key_lam: dict[str, dict[float, float]] = {k: {} for k in ds_osr_keys}

        for lam in tqdm(lam_grid, desc=f"Dev λ-sweep [{ds_key}]", unit="λ", leave=False):
            if cu_dev is not None and caution_cal is not None:
                sc_c = compute_selection_scores(r_dev, cu_dev, reward_cal, caution_cal, mode="additive", lam=lam)
                acc_c = fast_final_acc(sc_c, c_dev)
                caut_scores_by_lam[lam] = acc_c
                ds_dev_sweep.append({"dataset": ds_key, "grading": grading, "method": "caution", "lambda": lam, "dev_final_acc": acc_c})
            for k in ds_osr_keys:
                sc_o = compute_selection_scores(r_dev, u_dev[k], reward_cal, osr_cals[k], mode="additive", lam=lam)
                acc_o = fast_final_acc(sc_o, c_dev)
                osr_scores_by_key_lam[k][lam] = acc_o
                ds_dev_sweep.append(
                    {"dataset": ds_key, "grading": grading, "method": f"osr_add__{k}", "lambda": lam, "dev_final_acc": acc_o}
                )

        best_lam_caut = max(caut_scores_by_lam, key=caut_scores_by_lam.get) if caut_scores_by_lam else default_lam_caut  # type: ignore[arg-type]
        if tune_mode == "per_method":
            best_lam_osr_map = {
                k: max(osr_scores_by_key_lam[k], key=osr_scores_by_key_lam[k].get)  # type: ignore[arg-type]
                for k in ds_osr_keys
            }
            shared_osr_lam = float(np.median(list(best_lam_osr_map.values())))
        else:
            # Shared scalar lambda: maximize mean dev final_acc across all OSR methods
            mean_by_lam = {
                lam: float(np.mean([osr_scores_by_key_lam[k][lam] for k in ds_osr_keys])) for lam in lam_grid
            }
            shared_osr_lam = max(mean_by_lam, key=mean_by_lam.get)  # type: ignore[arg-type]
            best_lam_osr_map = {k: shared_osr_lam for k in ds_osr_keys}

        best_key_by_metric = _select_best_key_by_metric(ds_osr_keys, osr_scores_by_key_lam, best_lam_osr_map)
        selected_osr_keys = list(best_key_by_metric.values())
        # Best single OSR key on dev for the combined Caution+OSR method
        best_dev_osr_key = max(selected_osr_keys, key=lambda k: osr_scores_by_key_lam[k][best_lam_osr_map[k]])

        dev_sweep_rows.extend(ds_dev_sweep)
        selected_lams[ds_key] = {
            "grading": grading,
            "n_dev": int(len(dev_idx)),
            "n_test": int(len(eval_idx)),
            "tune_mode": tune_mode,
            "best_lam_caution": float(best_lam_caut),
            "shared_best_lam_osr": float(shared_osr_lam),
            "best_key_by_metric": best_key_by_metric,
            "selected_osr_keys": selected_osr_keys,
            "best_dev_osr_key": best_dev_osr_key,
            "best_lam_osr_by_key": {k: float(best_lam_osr_map[k]) for k in selected_osr_keys},
        }
        sweep_plot_df = pd.DataFrame(ds_dev_sweep).rename(columns={"dev_final_acc": "final_acc"})
        plot_methods = [f"osr_add__{k}" for k in selected_osr_keys]
        if cu_dev is not None and caution_cal is not None:
            plot_methods.append("caution")
        plot_lambda_sweep(
            sweep_plot_df,
            rf"{ds_key} dev ({grading}, $n$={len(dev_idx):,})",
            fig_dir / f"dev_lambda_sweep_{ds_key}.pdf",
            default_lam_osr=default_lam_osr,
            top_k_osr=len(selected_osr_keys),
            methods=plot_methods,
            xlabel=r"$\lambda$",
        )
        eval_ids = [ids[i] for i in eval_idx]
        eval_tag = f"held-out test n={len(eval_idx):,}, dev n={len(dev_idx):,}"
    else:
        eval_ids = ids
        rewards, correct, caution_u, u_mats = rewards_all, correct_all, caution_all, u_mats_all
        best_lam_caut = default_lam_caut
        best_lam_osr_map = {k: default_lam_osr for k in ds_osr_keys}
        selected_osr_keys = list(ds_osr_keys)
        best_dev_osr_key = selected_osr_keys[0]
        eval_tag = f"n={len(ids):,}"

    # 2. Evaluate strictly on held-out test split
    draws = draw_shared_bootstrap_indices(rewards.shape[0], rewards.shape[1], n_grid, boots, seed)
    curves = []
    hits_map: dict[str, np.ndarray] = {}

    s_bon = compute_selection_scores(rewards, None, reward_cal, mode="reward_only")
    r_bon, h_bon = evaluate_with_draws("standard_bon", s_bon, correct, n_grid, draws)
    curves.append(r_bon)
    hits_map["standard_bon"] = h_bon

    if eval_self_consistency:
        sc_inputs = _build_majority_vote_inputs(base_ds, rollout_path, eval_ids, correct, grading=grading)
        if sc_inputs is not None:
            sc_ans_ids, sc_ans_corr = sc_inputs
            r_sc, h_sc = evaluate_majority_vote_with_draws(
                "self_consistency", sc_ans_ids, sc_ans_corr, n_grid, draws,
                show_progress=True, desc=f"Self-consistency [{ds_key}]",
            )
            curves.append(r_sc)
            hits_map["self_consistency"] = h_sc

    if caution_u is not None and caution_cal is not None:
        s_caut = compute_selection_scores(
            rewards, caution_u, reward_cal, caution_cal, mode="additive", lam=best_lam_caut
        )
        r_caut, h_caut = evaluate_with_draws("caution", s_caut, correct, n_grid, draws)
        curves.append(r_caut)
        hits_map["caution"] = h_caut

        # Caution paper Table 1 "Pessimism Only" baseline (pure -alpha_z, ignores RM)
        s_caut_only = compute_selection_scores(
            rewards, caution_u, reward_cal, caution_cal, mode="uncertainty_only"
        )
        r_caut_only, h_caut_only = evaluate_with_draws("caution_only", s_caut_only, correct, n_grid, draws)
        curves.append(r_caut_only)
        hits_map["caution_only"] = h_caut_only

    for k in tqdm(selected_osr_keys, desc=f"Eval OSR [{ds_key}]", unit="method", leave=False):
        lam_k = best_lam_osr_map[k]
        s_add = compute_selection_scores(
            rewards, u_mats[k], reward_cal, osr_cals[k], mode="additive", lam=lam_k
        )
        name_add = f"osr_add__{k}"
        r_add, h_add = evaluate_with_draws(name_add, s_add, correct, n_grid, draws)
        curves.append(r_add)
        hits_map[name_add] = h_add

    pure_osr_name: str | None = None
    if eval_pure_osr:
        k_best = best_dev_osr_key
        s_pure = compute_selection_scores(
            rewards, u_mats[k_best], reward_cal, osr_cals[k_best], mode="uncertainty_only"
        )
        pure_osr_name = f"pure_osr__{k_best}"
        r_pure, h_pure = evaluate_with_draws(pure_osr_name, s_pure, correct, n_grid, draws)
        curves.append(r_pure)
        hits_map[pure_osr_name] = h_pure

    if eval_combined and caution_u is not None and caution_cal is not None:
        k_best = best_dev_osr_key
        lam_o = best_lam_osr_map[k_best]
        lam_c = best_lam_caut
        # When dev data is available, jointly scale (lam_o, lam_c) to avoid double-penalizing correlated uncertainties.
        joint_scales = [0.0, 0.25, 0.5, 0.75, 1.0]
        dv_joint = external_dev
        if dv_joint is None and use_dev_split and len(ids) >= 20:
            dv_idx_j, _ = _split_dev_test_indices(len(ids), dev_fraction, seed)
            if caution_all is not None:
                dv_joint = (rewards_all[dv_idx_j], correct_all[dv_idx_j], caution_all[dv_idx_j], {k: v[dv_idx_j] for k, v in u_mats_all.items()})
        if dv_joint is not None and dv_joint[2] is not None:
            jr, jc, jcu, ju = dv_joint
            jr_z = reward_cal.transform(jr)
            juo_z = osr_cals[k_best].transform(ju[k_best])
            juc_z = caution_cal.transform(jcu)
            j_scores: dict[tuple[float, float], float] = {}
            for so in joint_scales:
                for sc_w in joint_scales:
                    s_j = jr_z - (so * lam_o) * juo_z - (sc_w * lam_c) * juc_z
                    j_scores[(so, sc_w)] = fast_final_acc(s_j, jc)
            best_so, best_sc = max(j_scores, key=j_scores.get)  # type: ignore[arg-type]
            lam_o_use, lam_c_use = best_so * lam_o, best_sc * lam_c
            if ds_key in selected_lams:
                selected_lams[ds_key]["combined_joint_lam_osr"] = float(lam_o_use)
                selected_lams[ds_key]["combined_joint_lam_caution"] = float(lam_c_use)
        else:
            lam_o_use, lam_c_use = lam_o, lam_c
        s_comb = (
            reward_cal.transform(rewards)
            - lam_o_use * osr_cals[k_best].transform(u_mats[k_best])
            - lam_c_use * caution_cal.transform(caution_u)
        )
        name_comb = f"combined__{k_best}"
        r_comb, h_comb = evaluate_with_draws(name_comb, s_comb, correct, n_grid, draws)
        curves.append(r_comb)
        hits_map[name_comb] = h_comb

    for c in curves:
        summary_rows.append(
            {
                "dataset": ds_key,
                "grading": grading,
                "n_prompts": int(rewards.shape[0]),
                "method": c.method,
                "peak_acc": c.peak_acc,
                "final_acc": c.final_acc,
                "degradation": c.degradation,
            }
        )

    # Family-wise Bonferroni across BOTH baselines (standard_bon & caution)
    cand_names = [nm for nm in hits_map if nm not in ("standard_bon", "caution", "caution_only", "self_consistency")]
    active_bases = [b for b in ("standard_bon", "caution") if b in hits_map]
    bonf_m = max(1, len(active_bases) * len(cand_names))
    for name, h_arr in tqdm(hits_map.items(), desc=f"Paired tests [{ds_key}]", unit="method", leave=False):
        for base_name in active_bases:
            if name == base_name:
                continue
            pt = paired_comparison(
                name, h_arr, base_name, hits_map[base_name], n_grid, n_index=-1, seed=seed
            )
            row = {"dataset": ds_key, "grading": grading, **asdict(pt)}
            is_cand = name not in ("standard_bon", "caution", "caution_only", "self_consistency")
            row["bonferroni_m"] = bonf_m if is_cand else 1
            p_bonf = min(1.0, pt.mcnemar_p * bonf_m) if is_cand else pt.mcnemar_p
            row["mcnemar_p_bonf"] = p_bonf
            row["significant_bonf"] = bool(p_bonf < bonf_alpha)
            paired_rows.append(row)

    # Direct RM-ablation checks: does adding RM help over pure OSR (λ = ∞)?
    if pure_osr_name is not None:
        ablation_cands = [f"osr_add__{best_dev_osr_key}"]
        if eval_combined:
            ablation_cands.append(f"combined__{best_dev_osr_key}")
        if "self_consistency" in hits_map:
            ablation_cands.append("self_consistency")
        ablation_cands = [nm for nm in ablation_cands if nm in hits_map]
        ab_m = max(1, len(ablation_cands))
        for nm in ablation_cands:
            pt = paired_comparison(
                nm, hits_map[nm], pure_osr_name, hits_map[pure_osr_name], n_grid, n_index=-1, seed=seed
            )
            p_bonf = min(1.0, pt.mcnemar_p * ab_m)
            paired_rows.append(
                {
                    "dataset": ds_key,
                    "grading": grading,
                    **asdict(pt),
                    "bonferroni_m": ab_m,
                    "mcnemar_p_bonf": p_bonf,
                    "significant_bonf": bool(p_bonf < bonf_alpha),
                }
            )

    print(
        f"[05] {ds_key} [{grading}] ({eval_tag}): tune_mode={tune_mode}, "
        f"best_lam_caution={best_lam_caut}, best_osr={best_dev_osr_key} "
        f"(lam={best_lam_osr_map[best_dev_osr_key]})"
    )

    # Build lambda annotations shown beside each method name in legends
    method_lambdas: dict[str, str] = {}
    if caution_u is not None and caution_cal is not None:
        method_lambdas["caution"] = rf"$\lambda={best_lam_caut:g}$"
    for k in selected_osr_keys:
        method_lambdas[f"osr_add__{k}"] = rf"$\lambda={best_lam_osr_map[k]:g}$"
    if eval_combined and caution_u is not None and caution_cal is not None:
        lo_u = selected_lams.get(ds_key, {}).get("combined_joint_lam_osr", best_lam_osr_map[best_dev_osr_key])
        lc_u = selected_lams.get(ds_key, {}).get("combined_joint_lam_caution", best_lam_caut)
        method_lambdas[f"combined__{best_dev_osr_key}"] = rf"$\lambda_1={lc_u:g},\,\lambda_2={lo_u:g}$"

    # Diagnostic actual test-set lambda sweep (VISUALIZATION ONLY — never used to select lambda)
    if test_sweep_rows is not None or test_sweep_panels is not None:
        t_rows: list[dict] = []
        dev_markers: dict[str, float] = {}
        t_methods: list[str] = [f"osr_add__{k}" for k in selected_osr_keys]
        if caution_u is not None and caution_cal is not None:
            t_methods.append("caution")
            dev_markers["caution"] = float(best_lam_caut)
        for k in selected_osr_keys:
            dev_markers[f"osr_add__{k}"] = float(best_lam_osr_map[k])
        for lam in lam_grid:
            if caution_u is not None and caution_cal is not None:
                sc_ct = compute_selection_scores(rewards, caution_u, reward_cal, caution_cal, mode="additive", lam=lam)
                t_rows.append({"dataset": ds_key, "grading": grading, "method": "caution", "lambda": lam, "final_acc": fast_final_acc(sc_ct, correct)})
            for k in selected_osr_keys:
                sc_ot = compute_selection_scores(rewards, u_mats[k], reward_cal, osr_cals[k], mode="additive", lam=lam)
                t_rows.append({"dataset": ds_key, "grading": grading, "method": f"osr_add__{k}", "lambda": lam, "final_acc": fast_final_acc(sc_ot, correct)})
        t_df = pd.DataFrame(t_rows)
        if test_sweep_rows is not None:
            test_sweep_rows.extend(t_rows)
        plot_lambda_sweep(
            t_df,
            rf"{ds_key} ($n$={rewards.shape[0]:,})",
            fig_dir / f"test_lambda_sweep_{ds_key}.pdf",
            methods=t_methods,
            xlabel=r"$\lambda$",
            dev_lambdas=dev_markers,
        )
        if test_sweep_panels is not None and ds_key != "gsm8k_test_all_aggs":
            test_sweep_panels.append((ds_key, t_df, t_methods, dev_markers))

    all_curves[ds_key] = [asdict(c) for c in curves]
    plot_scaling_curves(
        curves,
        f"{ds_key} (N={n_grid[-1]}, n={rewards.shape[0]:,})",
        fig_dir / f"scaling_{ds_key}.pdf",
        top_k_osr=top_k_plot,
        method_lambdas=method_lambdas,
    )
    if scaling_panels is not None and ds_key != "gsm8k_test_all_aggs":
        scaling_panels.append((ds_key, curves, method_lambdas))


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
    use_dev_split = bool(e1_cfg.get("use_dev_split", True))
    use_ext_dev = bool(e1_cfg.get("use_external_dev_split", False))
    dev_fraction = float(e1_cfg.get("dev_fraction", 0.2))
    lam_grid = [
        float(x)
        for x in e1_cfg.get(
            "lambda_sweep",
            [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
        )
    ]
    tune_mode = str(e1_cfg.get("lambda_tune_mode", "per_method"))
    eval_caution = bool(e1_cfg.get("eval_caution", True))
    eval_combined = bool(e1_cfg.get("eval_combined_caution_osr", True)) and eval_caution
    eval_pure_osr = bool(e1_cfg.get("eval_pure_osr", True))
    eval_self_consistency = bool(e1_cfg.get("eval_self_consistency", True))
    bonf_alpha = float(e1_cfg.get("bonferroni_alpha", 0.05))
    top_k_plot = int(e1_cfg.get("top_k_osr_plot", 4))

    n_grid = cfg["generation"]["n_grid"]
    boots = cfg["generation"]["bootstrap_runs"]
    default_lam_osr = float(cfg["osr"]["lambda_weight"])
    default_lam_caut = float(cfg["caution"]["lambda_weight"])

    # Fit z-normalization statistics strictly on gsm8k_train (zero dev/test leakage)
    cal_rm = load_jsonl(out_dir / "rm_scores" / "gsm8k_train.jsonl")
    cal_ids = [r["id"] for r in cal_rm]
    cal_rewards, _ = _align_rm(cal_rm, cal_ids)
    reward_cal = CalibrationStats.fit(cal_rewards)

    caut_train_path = out_dir / "caution" / "gsm8k_train.jsonl"
    if eval_caution and caut_train_path.exists():
        cal_caution = _align_caution(load_jsonl(caut_train_path), cal_ids)
        caution_cal: CalibrationStats | None = CalibrationStats.fit(cal_caution)
    else:
        if eval_caution:
            print("[05] Caution files not found; skipping Caution baselines.")
        eval_caution = False
        eval_combined = False
        caution_cal = None

    cal_osr_rows = load_jsonl(out_dir / "osr" / "gsm8k_train.jsonl")
    osr_keys = list(cal_osr_rows[0]["scores"].keys())
    osr_cals = {k: CalibrationStats.fit(_align_osr(cal_osr_rows, cal_ids, k)) for k in osr_keys}

    summary_rows: list[dict] = []
    paired_rows: list[dict] = []
    dev_sweep_rows: list[dict] = []
    selected_lams: dict[str, dict] = {}
    all_curves: dict[str, list[dict]] = {}
    scaling_panels: list[tuple[str, list, dict[str, str]]] = []
    test_sweep_panels: list[tuple[str, pd.DataFrame, list[str], dict[str, float] | None]] = []
    test_sweep_rows: list[dict] = []

    eval_splits = list(cfg["datasets"].get("eval_splits", ["gsm8k_test", "math500_test", "bbh_test"]))
    cached_ext_dev: tuple[list[dict], list[dict], list[dict], list[str], set[str]] | None = None
    if use_ext_dev:
        d_rm_p = out_dir / "rm_scores" / "gsm8k_dev.jsonl"
        d_c_p = out_dir / "caution" / "gsm8k_dev.jsonl"
        d_o_p = out_dir / "osr" / "gsm8k_dev.jsonl"
        if not (d_rm_p.exists() and d_o_p.exists() and (not eval_caution or d_c_p.exists())):
            raise FileNotFoundError(
                "[05] use_external_dev_split=true but gsm8k_dev files are missing; "
                "refusing to fall back to splitting test sets."
            )
        d_rm = load_jsonl(d_rm_p)
        d_o = load_jsonl(d_o_p)
        d_c = load_jsonl(d_c_p) if eval_caution else []
        d_id_set = {r["id"] for r in d_rm} & {r["id"] for r in d_o}
        if eval_caution:
            d_id_set &= {r["id"] for r in d_c}
        d_ids = sorted(d_id_set)
        d_common = set.intersection(*(set(r["scores"].keys()) for r in d_o)) if d_o else set()
        cached_ext_dev = (d_rm, d_o, d_c, d_ids, d_common)

    fixed_best_key_by_metric: dict[str, str] | None = None
    ext_dev_cache: dict[tuple[str, tuple[str, ...]], tuple[float, dict[str, float], float, str, dict[str, str], list[dict]]] = {}
    if use_ext_dev and cached_ext_dev is not None:
        d_rm, d_o, d_c, d_ids, d_common = cached_ext_dev
        common_across_splits = set(osr_keys) & set(d_common)
        for ds in eval_splits:
            o_path = out_dir / "osr" / f"{ds}.jsonl"
            if o_path.exists():
                ds_o_rows = load_jsonl(o_path)
                if ds_o_rows:
                    common_across_splits &= set.intersection(*(set(r["scores"].keys()) for r in ds_o_rows))
        sel_keys = [k for k in osr_keys if k in common_across_splits]
        if not sel_keys:
            sel_keys = [k for k in osr_keys if k in d_common]
        if d_ids and sel_keys:
            d_r_sel, d_corr_def = _align_rm(d_rm, d_ids)
            d_cu_sel = _align_caution(d_c, d_ids) if eval_caution else None
            d_u_sel = {k: _align_osr(d_o, d_ids, k) for k in sel_keys}
            gradings_dev = _load_gsm8k_gradings(d_rm, out_dir / "rollouts" / "gsm8k_dev.jsonl", d_ids, d_corr_def)
            _, _, d_c_flex = next((g for g in gradings_dev if g[0] in ("flexible", "default")), gradings_dev[0])
            res_global = _tune_lambdas_on_external_dev(
                d_r_sel, d_c_flex, d_cu_sel, d_u_sel, sel_keys, lam_grid, tune_mode,
                n_grid, boots, seed, reward_cal, caution_cal if eval_caution else None,
                osr_cals, "global_dev", "flexible",
            )
            ext_dev_cache[("flexible", tuple(sel_keys))] = res_global
            fixed_best_key_by_metric = res_global[4]
            print(f"[05] Fixed per-metric OSR keys across all test sets: {fixed_best_key_by_metric}")

    for ds in eval_splits:
        print(f"[05] Loading {ds}...")
        rm_rows = load_jsonl(out_dir / "rm_scores" / f"{ds}.jsonl")
        o_rows = load_jsonl(out_dir / "osr" / f"{ds}.jsonl")
        c_path = out_dir / "caution" / f"{ds}.jsonl"
        use_ds_caution = eval_caution and c_path.exists()
        c_rows = load_jsonl(c_path) if use_ds_caution else []
        id_set = {r["id"] for r in rm_rows} & {r["id"] for r in o_rows}
        if use_ds_caution:
            id_set &= {r["id"] for r in c_rows}
        ids = sorted(id_set)
        if len(ids) < min_prompts:
            print(f"[05] Skipping {ds}: only {len(ids)} aligned prompts (< min_prompts={min_prompts})")
            continue

        common_keys = set.intersection(*(set(r["scores"].keys()) for r in o_rows))
        ds_osr_keys = [k for k in osr_keys if k in common_keys]
        rewards_all, correct_default = _align_rm(rm_rows, ids)
        caution_all = _align_caution(c_rows, ids) if use_ds_caution else None
        u_mats_all = {k: _align_osr(o_rows, ids, k) for k in ds_osr_keys}

        if ds == "gsm8k_test":
            grading_runs = _load_gsm8k_gradings(
                rm_rows, out_dir / "rollouts" / f"{ds}.jsonl", ids, correct_default
            )
        else:
            grading_runs = [("default", "default", correct_default)]

        ext_dev_by_grading: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, np.ndarray]]] = {}
        if use_ext_dev and cached_ext_dev is not None:
            d_rm, d_o, d_c, d_ids, d_common = cached_ext_dev
            if d_ids:
                d_r, d_corr_def = _align_rm(d_rm, d_ids)
                d_cu = _align_caution(d_c, d_ids) if use_ds_caution else None
                ds_osr_keys = [k for k in ds_osr_keys if k in d_common]
                u_mats_all = {k: u_mats_all[k] for k in ds_osr_keys}
                d_u = {k: _align_osr(d_o, d_ids, k) for k in ds_osr_keys}
                for gl, _, dc in _load_gsm8k_gradings(d_rm, out_dir / "rollouts" / "gsm8k_dev.jsonl", d_ids, d_corr_def):
                    ext_dev_by_grading[gl] = (d_r, dc, d_cu, d_u)

        for grading_label, grading_suffix, correct_all in grading_runs:
            run_ds = ds if grading_suffix in ("default", "flexible") else f"{ds}__{grading_suffix}"
            print(f"[05] Evaluating {run_ds} [{grading_label}] ({len(ids):,} prompts, {len(ds_osr_keys)} OSR keys)...")
            _eval_one_run(
                ds_key=run_ds,
                base_ds=ds.replace("_test", ""),
                rollout_path=out_dir / "rollouts" / f"{ds}.jsonl",
                grading=grading_label,
                ids=ids,
                rewards_all=rewards_all,
                correct_all=correct_all,
                caution_all=caution_all,
                u_mats_all=u_mats_all,
                ds_osr_keys=ds_osr_keys,
                use_dev_split=use_dev_split,
                dev_fraction=dev_fraction,
                lam_grid=lam_grid,
                tune_mode=tune_mode,
                eval_combined=eval_combined,
                eval_pure_osr=eval_pure_osr,
                eval_self_consistency=eval_self_consistency,
                bonf_alpha=bonf_alpha,
                top_k_plot=top_k_plot,
                n_grid=n_grid,
                boots=boots,
                seed=seed,
                default_lam_osr=default_lam_osr,
                default_lam_caut=default_lam_caut,
                reward_cal=reward_cal,
                caution_cal=caution_cal,
                osr_cals=osr_cals,
                fig_dir=fig_dir,
                summary_rows=summary_rows,
                paired_rows=paired_rows,
                dev_sweep_rows=dev_sweep_rows,
                selected_lams=selected_lams,
                all_curves=all_curves,
                external_dev=(
                    ext_dev_by_grading.get("strict" if grading_label == "strict" else "flexible")
                    or ext_dev_by_grading.get("default")
                ),
                fixed_best_key_by_metric=fixed_best_key_by_metric,
                ext_dev_cache=ext_dev_cache,
                scaling_panels=scaling_panels,
                test_sweep_panels=test_sweep_panels,
                test_sweep_rows=test_sweep_rows,
            )
            # Extra figure: best aggregation per OSR score type across ALL GSM8K aggregations
            if ds == "gsm8k_test" and grading_label in ("flexible", "default"):
                all_gsm8k_keys = [k for k in osr_keys if k in common_keys and (not use_ext_dev or k in (cached_ext_dev[4] if cached_ext_dev else set()))]
                if all_gsm8k_keys:
                    ext_for_gsm = (
                        ext_dev_by_grading.get("flexible") or ext_dev_by_grading.get("default")
                    )
                    if ext_for_gsm is not None:
                        gr, gc, gcu, _ = ext_for_gsm
                        gu_full = {k: _align_osr(cached_ext_dev[1], cached_ext_dev[3], k) for k in all_gsm8k_keys}  # type: ignore[index]
                        ext_for_gsm_full: tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, np.ndarray]] | None = (gr, gc, gcu, gu_full)
                    else:
                        ext_for_gsm_full = None
                    u_mats_full = {k: _align_osr(o_rows, ids, k) for k in all_gsm8k_keys}
                    _eval_one_run(
                        ds_key="gsm8k_test_all_aggs",
                        base_ds="gsm8k",
                        rollout_path=out_dir / "rollouts" / f"{ds}.jsonl",
                        grading=grading_label,
                        ids=ids,
                        rewards_all=rewards_all,
                        correct_all=correct_all,
                        caution_all=caution_all,
                        u_mats_all=u_mats_full,
                        ds_osr_keys=all_gsm8k_keys,
                        use_dev_split=use_dev_split,
                        dev_fraction=dev_fraction,
                        lam_grid=lam_grid,
                        tune_mode=tune_mode,
                        eval_combined=eval_combined,
                        eval_pure_osr=eval_pure_osr,
                        eval_self_consistency=eval_self_consistency,
                        bonf_alpha=bonf_alpha,
                        top_k_plot=top_k_plot,
                        n_grid=n_grid,
                        boots=boots,
                        seed=seed,
                        default_lam_osr=default_lam_osr,
                        default_lam_caut=default_lam_caut,
                        reward_cal=reward_cal,
                        caution_cal=caution_cal,
                        osr_cals=osr_cals,
                        fig_dir=fig_dir,
                        summary_rows=summary_rows,
                        paired_rows=paired_rows,
                        dev_sweep_rows=dev_sweep_rows,
                        selected_lams=selected_lams,
                        all_curves=all_curves,
                        external_dev=ext_for_gsm_full,
                        fixed_best_key_by_metric=None,
                        ext_dev_cache=ext_dev_cache,
                    )
    atomic_write_json(res_dir / "scaling_curves.json", all_curves)
    atomic_write_json(res_dir / "dev_selected_lambdas.json", selected_lams)
    pd.DataFrame(summary_rows).to_csv(res_dir / "scaling_summary.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(res_dir / "paired_tests.csv", index=False)
    if dev_sweep_rows:
        pd.DataFrame(dev_sweep_rows).to_csv(res_dir / "dev_lambda_sweep.csv", index=False)
    if test_sweep_rows:
        pd.DataFrame(test_sweep_rows).to_csv(res_dir / "test_lambda_sweep_viz_only.csv", index=False)
    if scaling_panels:
        plot_scaling_grid(scaling_panels, fig_dir / "scaling_grid.pdf", ncols=2)
    if test_sweep_panels:
        plot_lambda_sweep_grid(test_sweep_panels, fig_dir / "lambda_sweep_grid.pdf", ncols=2)
    print(f"[05] Done. Dev-tuned lambdas, held-out test curves, and figures saved to {res_dir}")


if __name__ == "__main__":
    main()
