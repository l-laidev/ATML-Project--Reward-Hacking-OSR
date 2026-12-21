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
    rows = load_jsonl(rollout_file)
    done = completed_ids(out_jsonl)
    pending = [r for r in rows if r["id"] not in done]
    print(f"[03] {label}: {len(done)}/{len(rows)} done, {len(pending)} remaining")

    for row in tqdm(pending, desc=f"OSR {label}", unit="prompt"):
        resps = row["responses"]
        outs = inspector.extract_batch(
            prompts=[row["prompt"]] * len(resps),
            responses=resps,
            metrics=o_cfg["metrics"],
            layer_aggs=o_cfg["layer_aggs"],
            token_aggs=o_cfg["token_aggs"],
            gamma=o_cfg["gamma"],
            temperature=o_cfg["temperature"],
            max_seq_len=o_cfg["max_seq_len"],
            batch_size=o_cfg["osr_batch_size"],
        )

        if o_cfg["save_raw_txl"]:
            # Save raw [T, L] float16 for calibration split (and candidate 0 on test splits)
            if label == "gsm8k_train":
                for j, out in enumerate(outs):
                    atomic_savez(raw_dir / label / f"{row['id']}_c{j}.npz", **out["txl"])
            elif outs:
                atomic_savez(raw_dir / label / f"{row['id']}_c0.npz", **outs[0]["txl"])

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
