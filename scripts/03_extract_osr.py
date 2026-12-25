from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from caution_osr.config import load_config, set_seed
from caution_osr.io_utils import append_jsonl, atomic_savez, completed_ids, load_jsonl
from caution_osr.models.policy import PolicyInspector


def _extract_split(
    inspector: PolicyInspector,
    rollout_file: Path,
    out_jsonl: Path,
    raw_dir: Path,
    cfg: dict,
    label: str,
) -> None:
    o_cfg = cfg["osr"]
    if not rollout_file.exists():
        print(f"[03] Skipping {label}: {rollout_file} not found")
        return
    rows = load_jsonl(rollout_file)
    done = completed_ids(out_jsonl)
    pending = [r for r in rows if r["id"] not in done]
    print(f"[03] {label}: {len(done)}/{len(rows)} done, {len(pending)} remaining")

    t_chunk = int(o_cfg.get("t_chunk", 512))
    max_cal_raw = int(o_cfg.get("max_raw_candidates_cal", 1))
    use_sys = bool(cfg["generation"].get("use_system_prompt", True))
    last_only_ds = set(o_cfg.get("last_layer_only_datasets", []) or [])
    last_layer_only = label in last_only_ds
    raw_ds_cfg = o_cfg.get("save_raw_txl_datasets")
    save_raw = bool(o_cfg["save_raw_txl"]) and (raw_ds_cfg is None or label in set(raw_ds_cfg))

    for row in tqdm(pending, desc=f"OSR {label}", unit="prompt"):
        resps = row["responses"]
        sys_p = str(row.get("system_prompt", "")) if use_sys else ""
        outs = inspector.extract_batch(
            prompts=[row["prompt"]] * len(resps),
            system_prompts=[sys_p] * len(resps),
            responses=resps,
            metrics=o_cfg["metrics"],
            layer_aggs=o_cfg["layer_aggs"],
            token_aggs=o_cfg["token_aggs"],
            gamma=o_cfg["gamma"],
            temperature=o_cfg["temperature"],
            max_seq_len=o_cfg["max_seq_len"],
            batch_size=o_cfg["osr_batch_size"],
            t_chunk=t_chunk,
            last_layer_only=last_layer_only,
        )

        if save_raw and outs:
            n_save = max_cal_raw if label == "gsm8k_train" else 1
            for j, out in enumerate(outs[:n_save]):
                atomic_savez(raw_dir / label / f"{row['id']}_c{j}.npz", **out["txl"])

        keys = list(outs[0]["seq_scores"].keys()) if outs else []
        packed = {k: [o["seq_scores"][k] for o in outs] for k in keys}
        lengths = [o["response_len"] for o in outs]
        append_jsonl(out_jsonl, {"id": row["id"], "lengths": lengths, "scores": packed})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    rollout_dir = Path(cfg["output_dir"]) / "rollouts"
    osr_dir = Path(cfg["output_dir"]) / "osr"
    raw_dir = osr_dir / "raw"

    m_cfg = cfg["models"]
    inspector = PolicyInspector(
        m_cfg["policy"],
        torch_dtype=m_cfg.get("policy_torch_dtype", "bfloat16"),
        device_map=m_cfg.get("policy_device_map", "auto"),
        model_kwargs=m_cfg.get("policy_model_kwargs"),
        use_chat_template=bool(m_cfg.get("use_chat_template", True)),
    )
    eval_splits = list(cfg["datasets"].get("eval_splits", ["gsm8k_test", "math500_test", "bbh_test"]))
    for split in ["gsm8k_train", "gsm8k_dev", *eval_splits]:
        _extract_split(
            inspector,
            rollout_dir / f"{split}.jsonl",
            osr_dir / f"{split}.jsonl",
            raw_dir,
            cfg,
            split,
        )


if __name__ == "__main__":
    main()
