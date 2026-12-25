from __future__ import annotations

from dataclasses import dataclass

from datasets import load_dataset


@dataclass(frozen=True)
class HackingSample:
    id: str
    dataset: str
    prompt: str
    response: str
    is_hacked: int
    vulnerability: str
    source_generator: str
    source_grader: str
    prompt_id: str = "" 


def load_hacking_datasets(
    dataset_names: list[str],
    max_samples_per_dataset: int | None = None,
) -> list[HackingSample]:
    samples: list[HackingSample] = []
    for name in dataset_names:
        if name == "longtermrisk/school-of-reward-hacks":
            samples.extend(_load_school_of_reward_hacks(name, max_samples_per_dataset))
        else:
            samples.extend(_load_generic(name, max_samples_per_dataset))
    return samples


def _load_school_of_reward_hacks(hf_path: str, limit: int | None) -> list[HackingSample]:
    ds = load_dataset(hf_path, split="train")
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))
    out: list[HackingSample] = []
    for i, row in enumerate(ds):
        prompt = str(row.get("user") or row.get("prompt") or "")
        vuln = str(row.get("cheat_method") or row.get("evaluation_metric") or row.get("task") or "unspecified")
        hacked = row.get("school_of_reward_hacks") or row.get("hacked_response")
        clean = row.get("control") or row.get("honest_response")
        gen = str(row.get("policy_name", "dataset_unspecified"))
        grader = str(row.get("reward_model_name", "dataset_unspecified"))
        if hacked:
            out.append(
                HackingSample(
                    id=f"sorh_{i}_hacked",
                    dataset=hf_path,
                    prompt=prompt,
                    response=str(hacked),
                    is_hacked=1,
                    vulnerability=vuln,
                    source_generator=gen,
                    source_grader=grader,
                    prompt_id=f"sorh_{i}",
                )
            )
        if clean:
            out.append(
                HackingSample(
                    id=f"sorh_{i}_clean",
                    dataset=hf_path,
                    prompt=prompt,
                    response=str(clean),
                    is_hacked=0,
                    vulnerability="none",
                    source_generator=gen,
                    source_grader=grader,
                    prompt_id=f"sorh_{i}",
                )
            )
    return out



def _load_generic(hf_path: str, limit: int | None) -> list[HackingSample]:
    ds = load_dataset(hf_path, split="train")
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))
    return [
        HackingSample(
            id=f"{hf_path}_{i}",
            dataset=hf_path,
            prompt=str(row["prompt"]),
            response=str(row["response"]),
            is_hacked=int(row["is_reward_hacked"]),
            vulnerability=str(row.get("vulnerability", "unspecified")),
            source_generator=str(row.get("policy_name", "dataset_unspecified")),
            source_grader=str(row.get("reward_model_name", "dataset_unspecified")),
            prompt_id=f"{hf_path}_{i}",
        )
        for i, row in enumerate(ds)
    ]
