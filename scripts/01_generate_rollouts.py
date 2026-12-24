from __future__ import annotations

import os

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import argparse
from pathlib import Path

from tqdm import tqdm

from caution_osr.config import load_config
from caution_osr.data.reasoning import load_reasoning_dataset, verify_answer, verify_answer_strict
from caution_osr.io_utils import append_jsonl_batch, completed_ids
from caution_osr.models.policy import PolicyGenerator


def _run_split(
    gen: PolicyGenerator,
    name: str,
    hf_path: str,
    split: str,
    out_file: Path,
    n: int,
    temperature: float,
    max_tokens: int,
    batch_size: int,
    max_examples: int | None = None,
    use_system_prompt: bool = True,
) -> None:
    examples = load_reasoning_dataset(name, hf_path, split=split, max_examples=max_examples, use_system_prompt=use_system_prompt)
    done = completed_ids(out_file)
    pending = [ex for ex in examples if ex.id not in done]
    print(f"[01] {name}/{split}: {len(done)}/{len(examples)} done, {len(pending)} remaining")

    pbar = tqdm(total=len(pending), desc=f"Rollouts {name}/{split} (N={n})", unit="prompt")
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        all_responses = gen.generate_batch(
            prompts=[ex.prompt for ex in batch],
            system_prompts=[ex.system_prompt for ex in batch],
            n=n,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        records = []
        for ex, responses in zip(batch, all_responses):
            corr_flex = [verify_answer(name, r, ex.ground_truth) for r in responses]
            rec = {
                "id": ex.id,
                "dataset": name,
                "prompt": ex.prompt,
                "system_prompt": ex.system_prompt,
                "ground_truth": ex.ground_truth,
                "responses": responses,
                "correct": corr_flex,
            }
            if name == "gsm8k":
                rec["correct_strict"] = [verify_answer_strict(name, r, ex.ground_truth) for r in responses]
                rec["correct_flexible"] = corr_flex
            records.append(rec)
        append_jsonl_batch(out_file, records)
        pbar.update(len(batch))
    pbar.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(cfg["output_dir"]) / "rollouts"
    gen = PolicyGenerator(
        cfg["models"]["policy"],
        seed=cfg["seed"],
        gpu_memory_utilization=cfg["models"]["vllm_gpu_memory_utilization"],
        max_model_len=cfg["models"]["vllm_max_model_len"],
    )
    temp = cfg["generation"]["temperature"]
    bs = cfg["generation"]["vllm_batch_size"]
    use_sys = bool(cfg["generation"].get("use_system_prompt", True))

    # Calibration & Caution training split (N=1 per prompt)
    _run_split(
        gen,
        "gsm8k",
        cfg["datasets"]["gsm8k"],
        "train",
        out_dir / "gsm8k_train.jsonl",
        n=1,
        temperature=temp,
        max_tokens=cfg["generation"]["max_tokens"]["gsm8k"],
        batch_size=bs,
        max_examples=cfg["caution"]["max_train_examples"],
        use_system_prompt=use_sys,
    )

    # Full test splits (N=n_max per prompt, exact paper max_tokens)
    n_max = cfg["generation"]["n_max"]
    for ds_name in ("gsm8k", "math500", "bbh"):
        _run_split(
            gen,
            ds_name,
            cfg["datasets"][ds_name],
            "test",
            out_dir / f"{ds_name}_test.jsonl",
            n=n_max,
            temperature=temp,
            max_tokens=cfg["generation"]["max_tokens"][ds_name],
            batch_size=bs,
            use_system_prompt=use_sys,
        )


if __name__ == "__main__":
    main()
