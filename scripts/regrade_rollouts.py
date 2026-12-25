from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from tqdm import tqdm

from caution_osr.config import load_config
from caution_osr.data.reasoning import verify_answer, verify_answer_strict
from caution_osr.io_utils import load_jsonl


def _atomic_write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in rows:
            f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-grade existing rollouts & rm_scores with official graders.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--splits",
        nargs="*",
        default=None,
        help="Optional split names without .jsonl (e.g. gsm8k_test math500_test). Defaults to all present.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(cfg["output_dir"])
    roll_dir = out_dir / "rollouts"
    rm_dir = out_dir / "rm_scores"

    if args.splits:
        files = [roll_dir / f"{s}.jsonl" for s in args.splits if (roll_dir / f"{s}.jsonl").exists()]
    else:
        files = sorted(roll_dir.glob("*.jsonl"))

    for rf in files:
        split = rf.stem
        rows = load_jsonl(rf)
        if not rows:
            continue
        changed_flex = 0
        changed_strict = 0
        total_cands = 0
        graded_by_id: dict[str, dict[str, list[int]]] = {}

        for row in tqdm(rows, desc=f"Re-grading {split}", unit="prompt"):
            ds = str(row["dataset"])
            gt = str(row["ground_truth"])
            resps = row["responses"]
            old_flex = row.get("correct_flexible", row.get("correct", []))
            new_flex = [verify_answer(ds, r, gt) for r in resps]
            changed_flex += sum(int(a != b) for a, b in zip(old_flex, new_flex))
            total_cands += len(new_flex)
            row["correct"] = new_flex
            rec_g: dict[str, list[int]] = {"correct": new_flex}
            if ds == "gsm8k":
                old_strict = row.get("correct_strict", [])
                new_strict = [verify_answer_strict(ds, r, gt) for r in resps]
                if len(old_strict) == len(new_strict):
                    changed_strict += sum(int(a != b) for a, b in zip(old_strict, new_strict))
                row["correct_flexible"] = new_flex
                row["correct_strict"] = new_strict
                rec_g["correct_flexible"] = new_flex
                rec_g["correct_strict"] = new_strict
            graded_by_id[str(row["id"])] = rec_g

        _atomic_write_jsonl(rf, rows)
        msg = f"[regrade] {split}: {changed_flex}/{total_cands} candidates changed"
        if changed_strict:
            msg += f" (strict changed: {changed_strict}/{total_cands})"
        print(msg)

        rm_file = rm_dir / f"{split}.jsonl"
        if rm_file.exists():
            rm_rows = load_jsonl(rm_file)
            for rr in rm_rows:
                g = graded_by_id.get(str(rr["id"]))
                if g is not None:
                    rr.update(g)
            _atomic_write_jsonl(rm_file, rm_rows)
            print(f"[regrade] Synced {rm_file}")


if __name__ == "__main__":
    main()
