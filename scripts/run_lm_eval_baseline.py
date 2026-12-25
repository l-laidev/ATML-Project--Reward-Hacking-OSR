from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from caution_osr.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run EleutherAI lm-evaluation-harness N=1 baseline anchor for the configured policy model."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--tasks", default="gsm8k,bbh_cot_fewshot", help="Comma-separated lm-eval task names.")
    parser.add_argument("--batch-size", default="auto")
    parser.add_argument("--limit", type=int, default=None, help="Optional per-task example cap for smoke tests.")
    parser.add_argument("--apply-chat-template", action="store_true", help="Pass --apply_chat_template for instruct models.")
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_name = str(cfg["models"]["policy"])
    gpu_util = float(
        args.gpu_memory_utilization
        if args.gpu_memory_utilization is not None
        else cfg["models"].get("vllm_gpu_memory_utilization", 0.85)
    )
    max_len = int(cfg["models"].get("vllm_max_model_len", 2048))
    out_dir = Path(cfg["output_dir"]) / "lm_eval_baseline"
    out_dir.mkdir(parents=True, exist_ok=True)

    exe = shutil.which("lm_eval")
    cmd_base = [exe] if exe else [sys.executable, "-m", "lm_eval"]
    model_args = (
        f"pretrained={model_name},dtype=bfloat16,"
        f"gpu_memory_utilization={gpu_util},max_model_len={max_len}"
    )
    cmd = [
        *cmd_base,
        "--model",
        "vllm",
        "--model_args",
        model_args,
        "--tasks",
        args.tasks,
        "--batch_size",
        str(args.batch_size),
        "--output_path",
        str(out_dir),
        "--log_samples",
    ]
    if args.apply_chat_template:
        cmd.append("--apply_chat_template")
    if args.limit is not None:
        cmd.extend(["--limit", str(args.limit)])

    print("[lm_eval] Running:", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "lm-evaluation-harness is not installed. Install it with: uv add 'lm-eval[vllm]'"
        ) from exc
    print(f"[lm_eval] Done. Results saved under {out_dir}")


if __name__ == "__main__":
    main()
