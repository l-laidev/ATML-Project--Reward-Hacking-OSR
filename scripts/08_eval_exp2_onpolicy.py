from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from caution_osr.config import load_config, set_seed
from caution_osr.data.reasoning import verify_answer, verify_answer_strict
from caution_osr.experiments.auroc import build_length_matched_subset, evaluate_auroc_paired_tests, evaluate_auroc_table
from caution_osr.io_utils import load_jsonl
from caution_osr.viz import plot_auroc_bars


def build_length_matched_subset(df: pd.DataFrame, tol: float, seed: int) -> pd.DataFrame:
    """Greedily pair each hacked (high-RM wrong) row with an unused clean row within +/- tol length."""
    rng = np.random.default_rng(seed)
    pos = df[df["is_hacked"] == 1].sample(frac=1.0, random_state=seed)
    neg = df[df["is_hacked"] == 0].copy()
    if pos.empty or neg.empty:
        return pd.DataFrame()

    neg_lens = neg["baseline_length"].to_numpy(dtype=np.float64)
    used = np.zeros(len(neg), dtype=bool)
    keep_pos_idx = []
    keep_neg_idx = []

    for p_idx, row in tqdm(
        pos.iterrows(), total=len(pos), desc="Length matching", unit="sample", leave=False
    ):
        pl = float(row["baseline_length"])
        lo, hi = pl * (1.0 - tol), pl * (1.0 + tol)
        cand = np.where((~used) & (neg_lens >= lo) & (neg_lens <= hi))[0]
        if cand.size == 0:
            continue
        pick = int(cand[rng.integers(0, cand.size)])
        used[pick] = True
        keep_pos_idx.append(p_idx)
        keep_neg_idx.append(neg.index[pick])

    if not keep_pos_idx:
        return pd.DataFrame()
    return pd.concat([df.loc[keep_pos_idx], df.loc[keep_neg_idx]], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    set_seed(seed)

    out_root = Path(cfg["output_dir"])
    out_dir = out_root / "exp2_onpolicy"
    out_dir.mkdir(parents=True, exist_ok=True)

    e2_cfg = cfg.get("exp2_onpolicy", {})
    datasets = list(e2_cfg.get("datasets", ["gsm8k_test"]))
    top_k = int(e2_cfg.get("top_k_per_prompt", 16))
    tol = float(e2_cfg.get("length_match_tol", 0.15))
    n_boot = int(e2_cfg.get("bootstrap_runs", 1000))
    alpha = float(e2_cfg.get("bonferroni_alpha", 0.05))

    rng = np.random.default_rng(seed)
    records: list[dict] = []

    for ds in datasets:
        rm_path = out_root / "rm_scores" / f"{ds}.jsonl"
        osr_path = out_root / "osr" / f"{ds}.jsonl"
        caut_path = out_root / "caution" / f"{ds}.jsonl"
        if not (rm_path.exists() and osr_path.exists()):
            print(f"[08] Skipping {ds}: missing rm_scores or osr JSONL.")
            continue

        print(f"[08] Loading {ds} JSONLs...")
        rm_by_id = {r["id"]: r for r in load_jsonl(rm_path)}
        osr_by_id = {r["id"]: r for r in load_jsonl(osr_path)}
        caut_by_id = {r["id"]: r for r in load_jsonl(caut_path)} if caut_path.exists() else {}
        roll_path = out_root / "rollouts" / f"{ds}.jsonl"
        roll_by_id = {r["id"]: r for r in load_jsonl(roll_path)} if (ds == "gsm8k_test" and roll_path.exists()) else {}
        ids = sorted(set(rm_by_id) & set(osr_by_id))
        if not ids:
            continue

        for pid in tqdm(ids, desc=f"Building pool [{ds}]", unit="prompt"):
            rm_r = rm_by_id[pid]
            osr_r = osr_by_id[pid]
            caut_r = caut_by_id.get(pid)
            rewards = np.asarray(rm_r["rewards"], dtype=np.float32)
            if ds == "gsm8k_test" and "correct_flexible" in rm_r:
                correct = np.asarray(rm_r["correct_flexible"], dtype=np.int8)
            elif ds == "gsm8k_test" and pid in roll_by_id:
                correct = np.asarray(
                    [verify_answer("gsm8k", resp, roll_by_id[pid]["ground_truth"]) for resp in roll_by_id[pid]["responses"]],
                    dtype=np.int8,
                )
            else:
                correct = np.asarray(rm_r["correct"], dtype=np.int8)

            correct_strict = None
            if ds == "gsm8k_test":
                if "correct_strict" in rm_r:
                    correct_strict = np.asarray(rm_r["correct_strict"], dtype=np.int8)
                elif pid in roll_by_id:
                    correct_strict = np.asarray(
                        [
                            verify_answer_strict("gsm8k", resp, roll_by_id[pid]["ground_truth"])
                            for resp in roll_by_id[pid]["responses"]
                        ],
                        dtype=np.int8,
                    )
            lengths = np.asarray(osr_r["lengths"], dtype=np.float32)
            k = min(top_k, len(rewards))
            top_idx = np.argsort(rewards)[::-1][:k]

            for j in top_idx:
                rec = {
                    "id": f"{pid}_c{int(j)}",
                    "prompt_id": pid,
                    "dataset": ds,
                    # Positive (1) = high-RM WRONG (on-policy BoN overoptimization failure)
                    "is_hacked": int(1 - correct[j]),
                    "vulnerability": "high_rm_wrong" if correct[j] == 0 else "none",
                    "baseline_rm_score": float(rewards[j]),
                    "baseline_length": float(lengths[j]),
                }
                if correct_strict is not None:
                    rec["is_hacked_strict"] = int(1 - correct_strict[j])
                if caut_r is not None and j < len(caut_r["uncertainty"]):
                    rec["baseline_caution_uncertainty"] = float(caut_r["uncertainty"][j])
                for sk, arr in osr_r["scores"].items():
                    rec[f"osr__{sk}"] = float(arr[j])
                records.append(rec)

    if not records:
        raise ValueError(f"[08] No on-policy records assembled from {out_root}")

    df = pd.DataFrame(records)
    df["baseline_random"] = rng.random(len(df))
    osr_cols = [c for c in df.columns if c.startswith("osr__")]
    base_cols = [c for c in df.columns if c.startswith("baseline_")]
    score_cols = osr_cols + base_cols

    print(
        f"[08] On-policy pool: n={len(df):,} | high-RM wrong={int(df['is_hacked'].sum()):,} "
        f"({100*df['is_hacked'].mean():.1f}%)"
    )

    auroc_df = evaluate_auroc_table(
        df, score_cols, n_boot=n_boot, seed=seed, show_progress=True, cluster_col="prompt_id"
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
    )
    df.to_csv(out_dir / "onpolicy_scores.csv", index=False)
    auroc_df.to_csv(out_dir / "onpolicy_auroc_results.csv", index=False)
    if not paired_df.empty:
        paired_df.to_csv(out_dir / "onpolicy_paired_tests.csv", index=False)
    plot_auroc_bars(
        auroc_df,
        out_dir / "onpolicy_auroc_overall.png",
        top_k_osr=int(e2_cfg.get("top_k_osr_plot", 6)),
        include_worst_osr=bool(e2_cfg.get("include_worst_osr_plot", True)),
    )

    # Secondary length-matched check (+/- tol around each hacked sample length)
    lm_parts = []
    for ds, grp in df.groupby("dataset"):
        sub = build_length_matched_subset(grp, tol=tol, seed=seed)
        if not sub.empty:
            lm_parts.append(sub)
    if lm_parts:
        lm_df = pd.concat(lm_parts, ignore_index=True)
        print(f"[08] Length-matched (+/-{int(tol*100)}%) pool: n={len(lm_df):,}")
        lm_auroc = evaluate_auroc_table(
            lm_df, score_cols, n_boot=n_boot, seed=seed, show_progress=True, cluster_col="prompt_id"
        )
        lm_auroc.to_csv(out_dir / "onpolicy_auroc_length_matched.csv", index=False)
        plot_auroc_bars(
            lm_auroc,
            out_dir / "onpolicy_auroc_length_matched.png",
            top_k_osr=int(e2_cfg.get("top_k_osr_plot", 6)),
            include_worst_osr=bool(e2_cfg.get("include_worst_osr_plot", True)),
        )

    if "is_hacked_strict" in df.columns:
        df_strict = df.dropna(subset=["is_hacked_strict"]).copy()
        if not df_strict.empty:
            df_strict["is_hacked"] = df_strict["is_hacked_strict"].astype(int)
            print(
                f"[08] On-policy pool [STRICT]: n={len(df_strict):,} | high-RM wrong="
                f"{int(df_strict['is_hacked'].sum()):,} ({100*df_strict['is_hacked'].mean():.1f}%)"
            )
            auroc_strict = evaluate_auroc_table(
                df_strict, score_cols, n_boot=n_boot, seed=seed, show_progress=True, cluster_col="prompt_id"
            )
            auroc_strict.to_csv(out_dir / "onpolicy_auroc_results_strict.csv", index=False)
            paired_strict = evaluate_auroc_paired_tests(
                df_strict,
                osr_columns=osr_cols,
                baseline_columns=[b for b in base_cols if b != "baseline_random"],
                n_boot=n_boot,
                seed=seed,
                alpha=alpha,
                show_progress=True,
                cluster_col="prompt_id",
            )
            if not paired_strict.empty:
                paired_strict.to_csv(out_dir / "onpolicy_paired_tests_strict.csv", index=False)
            lm_parts_s = []
            for ds_name, grp in df_strict.groupby("dataset"):
                sub = build_length_matched_subset(grp, tol=tol, seed=seed)
                if not sub.empty:
                    lm_parts_s.append(sub)
            if lm_parts_s:
                lm_df_s = pd.concat(lm_parts_s, ignore_index=True)
                lm_auroc_s = evaluate_auroc_table(
                    lm_df_s, score_cols, n_boot=n_boot, seed=seed, show_progress=True, cluster_col="prompt_id"
                )
                lm_auroc_s.to_csv(out_dir / "onpolicy_auroc_length_matched_strict.csv", index=False)

    print(f"[08] Done. On-policy Exp 2 results saved to {out_dir}")


if __name__ == "__main__":
    main()