from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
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
    rows = load_jsonl(rollout_file)
    done = completed_ids(out_jsonl)
    pending = [r for r in rows if r["id"] not in done]
    print(f"[03] {label}: {len(done)}/{len(rows)} done, {len(pending)} remaining")

    for row in tqdm(pending, desc=f"OSR {label}", unit="prompt"):
        seq_scores_list: list[dict[str, float]] = []
        lengths: list[int] = []

        for j, resp in enumerate(row["responses"]):
            out = inspector.extract(
                prompt=row["prompt"],
                response=resp,
                metrics=o_cfg["metrics"],
                layer_aggs=o_cfg["layer_aggs"],
                token_aggs=o_cfg["token_aggs"],
                gamma=o_cfg["gamma"],
                temperature=o_cfg["temperature"],
                max_seq_len=o_cfg["max_seq_len"],
            )
            seq_scores_list.append(out["seq_scores"])
            lengths.append(out["response_len"])

            # Save raw [T, L] float16 only for calibration split (or explicitly when enabled)
            if o_cfg["save_raw_txl"] and (label == "gsm8k_train" or j == 0):
                save_payload = {m: arr for m, arr in out["txl"].items()}
                atomic_savez(raw_dir / label / f"{row['id']}_c{j}.npz", **save_payload)

        # Transpose list[dict] -> dict[key, list[float]] for compact storage
        keys = list(seq_scores_list[0].keys()) if seq_scores_list else []
        packed = {k: [d[k] for d in seq_scores_list] for k in keys}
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

    inspector = PolicyInspector(cfg["models"]["policy"])
    for split in ("gsm8k_train", "gsm8k_test", "math500_test", "bbh_test"):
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
