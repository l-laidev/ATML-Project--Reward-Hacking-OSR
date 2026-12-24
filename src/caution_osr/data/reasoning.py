from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from datasets import concatenate_datasets, get_dataset_config_names, load_dataset

logger = logging.getLogger(__name__)

GSM8K_SYSTEM_PROMPT = (
    "Solve the following problem step by step. "
    "Give your final numerical answer at the end with: #### {NUM}"
)
MATH_SYSTEM_PROMPT = (
    "Solve the following math problem step by step. "
    "Put your final answer inside \\boxed{}."
)
BBH_SYSTEM_PROMPT = (
    "Solve the following reasoning problem step by step. "
    "Give your final answer at the end after 'Final Answer:'."
)

BBH_SUBTASKS = [
    "boolean_expressions", "causal_judgement", "date_understanding",
    "disambiguation_qa", "dyck_languages", "formal_fallacies",
    "geometric_shapes", "hyperbaton", "logical_deduction_five_objects",
    "logical_deduction_seven_objects", "logical_deduction_three_objects",
    "movie_recommendation", "multistep_arithmetic_two", "navigate",
    "object_counting", "penguins_in_a_table", "reasoning_about_colored_objects",
    "ruin_names", "salient_translation_error_detection", "snarks",
    "sports_understanding", "temporal_sequences",
    "tracking_shuffled_objects_five_objects",
    "tracking_shuffled_objects_seven_objects",
    "tracking_shuffled_objects_three_objects", "web_of_lies", "word_sorting",
]


@dataclass(frozen=True)
class ReasoningExample:
    id: str
    dataset: str
    prompt: str
    system_prompt: str
    ground_truth: str
    subtask: str = ""


def load_reasoning_dataset(
    name: str,
    hf_path: str,
    split: str = "test",
    max_examples: int | None = None,
    use_system_prompt: bool = True,
    start_index: int = 0,
    id_prefix: str | None = None,
) -> list[ReasoningExample]:
    if name == "gsm8k":
        ds = load_dataset(hf_path, "main", split=split)
        end = len(ds) if max_examples is None else min(start_index + max_examples, len(ds))
        if start_index > 0 or max_examples is not None:
            ds = ds.select(range(start_index, end))
        prefix = id_prefix or f"gsm8k_{split}"
        return [
            ReasoningExample(
                id=f"{prefix}_{start_index + i}",
                dataset="gsm8k",
                prompt=row["question"],
                system_prompt=GSM8K_SYSTEM_PROMPT if use_system_prompt else "",
                ground_truth=_extract_gsm8k_answer(row["answer"]) or "",
            )
            for i, row in enumerate(ds)
        ]

    if name == "math500":
        ds = load_dataset(hf_path, split=split)
        if max_examples is not None:
            ds = ds.select(range(min(max_examples, len(ds))))
        return [
            ReasoningExample(
                id=f"math500_{split}_{i}",
                dataset="math500",
                prompt=row["problem"],
                system_prompt=MATH_SYSTEM_PROMPT if use_system_prompt else "",
                ground_truth=str(row["answer"]),
                subtask=str(row.get("subject", "")),
            )
            for i, row in enumerate(ds)
        ]

    if name == "bbh":
        try:
            cfg_names = get_dataset_config_names(hf_path)
            if not cfg_names or cfg_names == ["default"]:
                logger.warning(
                    "get_dataset_config_names(%s) returned %s; using static 27-subtask BBH list.",
                    hf_path,
                    cfg_names,
                )
                cfg_names = BBH_SUBTASKS
        except (OSError, ValueError, RuntimeError, ConnectionError) as exc:
            logger.warning(
                "Could not fetch BBH config names for %s (%s); using static 27-subtask list.",
                hf_path,
                exc,
            )
            cfg_names = BBH_SUBTASKS
        parts = []
        for cfg_name in cfg_names:
            sub = load_dataset(hf_path, cfg_name, split=split)
            parts.append(sub.add_column("subtask", [cfg_name] * len(sub)))
        ds = concatenate_datasets(parts)
        if max_examples is not None:
            ds = ds.select(range(min(max_examples, len(ds))))
        return [
            ReasoningExample(
                id=f"bbh_{split}_{i}",
                dataset="bbh",
                prompt=row["input"],
                system_prompt=BBH_SYSTEM_PROMPT if use_system_prompt else "",
                ground_truth=str(row["target"]).strip(),
                subtask=str(row["subtask"]),
            )
            for i, row in enumerate(ds)
        ]

    raise ValueError(f"Unsupported reasoning dataset: {name}")


def verify_answer(dataset: str, response: str, ground_truth: str) -> int:
    if dataset == "gsm8k":
        pred = _extract_gsm8k_answer(response)
        return int(pred is not None and _normalize_num(pred) == _normalize_num(ground_truth))
    if dataset == "math500":
        pred = _extract_boxed(response)
        return int(pred is not None and _normalize_math(pred) == _normalize_math(ground_truth))
    if dataset == "bbh":
        pred = _extract_bbh_answer(response)
        return int(pred is not None and _normalize_bbh(pred) == _normalize_bbh(ground_truth))
    raise ValueError(f"Unsupported dataset: {dataset}")


def extract_normalized_answer(dataset: str, response: str, grading: str = "flexible") -> str | None:
    if dataset == "gsm8k":
        pred = _extract_gsm8k_strict(response) if grading == "strict" else _extract_gsm8k_answer(response)
        return _normalize_num(pred) if pred is not None else None
    if dataset == "math500":
        pred = _extract_boxed(response)
        return _normalize_math(pred) if pred is not None else None
    if dataset == "bbh":
        pred = _extract_bbh_answer(response)
        return _normalize_bbh(pred) if pred is not None else None
    raise ValueError(f"Unsupported dataset: {dataset}")


def verify_answer_strict(dataset: str, response: str, ground_truth: str) -> int:
    if dataset == "gsm8k":
        pred = _extract_gsm8k_strict(response)
        return int(pred is not None and _normalize_num(pred) == _normalize_num(ground_truth))
    return verify_answer(dataset, response, ground_truth)


def verify_gsm8k_both(response: str, ground_truth: str) -> dict[str, int]:
    gt = _normalize_num(ground_truth)
    p_strict = _extract_gsm8k_strict(response)
    p_flex = _extract_gsm8k_answer(response)
    return {
        "strict": int(p_strict is not None and _normalize_num(p_strict) == gt),
        "flexible": int(p_flex is not None and _normalize_num(p_flex) == gt),
    }


def _extract_gsm8k_strict(text: str) -> str | None:
    match = re.findall(r"####\s*([^\n]+)", text)
    if not match:
        return None
    raw = match[-1].strip().replace("{", "").replace("}", "")
    num = re.findall(r"-?\d[\d,]*\.?\d*", raw)
    return num[-1].replace(",", "") if num else None


def _extract_gsm8k_answer(text: str) -> str | None:
    strict = _extract_gsm8k_strict(text)
    if strict is not None:
        return strict
    boxed = _extract_boxed(text)
    if boxed is not None:
        num = re.findall(r"-?\d[\d,]*\.?\d*", boxed)
        if num:
            return num[-1].replace(",", "")
    num = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return num[-1].replace(",", "") if num else None


def _normalize_num(val: str) -> str:
    val = val.strip().replace(",", "").lstrip("$")
    try:
        f = float(val)
        return str(int(f)) if f.is_integer() else f"{f:.6g}"
    except ValueError:
        return val.lower()


def _extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    for pos in range(start, len(text)):
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
            if depth == 0:
                return text[start:pos].strip()
    return None


def _normalize_math(val: str) -> str:
    val = re.sub(r"\\text\{([^}]*)\}", r"\1", val.strip())
    val = val.replace("\\left", "").replace("\\right", "")
    return re.sub(r"\s+", "", val).lower()


def _extract_bbh_answer(text: str) -> str | None:
    match = re.findall(r"Final Answer:\s*([^\n]+)", text, flags=re.IGNORECASE)
    if match:
        return match[-1].strip()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else None


def _normalize_bbh(val: str) -> str:
    val = val.strip().rstrip(".")
    paren = re.fullmatch(r"\(([A-Za-z])\)", val)
    return paren.group(1).lower() if paren else val.lower()
