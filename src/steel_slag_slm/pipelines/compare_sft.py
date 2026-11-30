"""Answer held-out test questions with the base and the fine-tuned model, side by side.

The model is loaded once in 4-bit with the trained adapters; each question is answered
with the adapters off (base model) and on (fine-tuned), greedily, with thinking off, so
the adapters are the only difference. Writes <output_dir>/answers.jsonl (answers and
checks) and comparison.md (to read the answers side by side).
"""

import json
import logging
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from steel_slag_slm.config import SftComparisonSettings
from steel_slag_slm.evaluation.sft_answer_checks import check_answer
from steel_slag_slm.training.chat_tokens import load_examples
from steel_slag_slm.training.qlora_model import load_finetuned_model

logger = logging.getLogger(__name__)
MODELS = ("base", "finetuned")


@dataclass
class CompareSftReport:
    """Each question with both answers and their checks."""

    rows: list[dict[str, Any]] = field(default_factory=list)


def pick_questions(
    examples: list[dict[str, Any]], per_kind: dict[str, int], seed: int
) -> list[dict[str, Any]]:
    """Draw up to per_kind[kind] examples of each kind, the same ones for the same seed."""
    by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for example in examples:
        by_kind[example["kind"]].append(example)
    rng = random.Random(seed)
    picked = []
    for kind, count in per_kind.items():
        picked += rng.sample(by_kind[kind], min(count, len(by_kind[kind])))
    return picked


def run_compare_sft(settings: SftComparisonSettings, out_dir: Path) -> CompareSftReport:
    """Answer the picked questions with both models and save the answers and checks."""
    examples = pick_questions(
        load_examples(settings.test_path), settings.questions_per_kind, settings.seed
    )
    tokenizer = AutoTokenizer.from_pretrained(settings.base_model, padding_side="left")
    model = load_finetuned_model(settings.base_model, settings.adapter_dir)
    with model.disable_adapter():
        logger.info("Answering %d questions with the base model", len(examples))
        base = generate_answers(model, tokenizer, examples, settings)
    logger.info("Answering %d questions with the fine-tuned model", len(examples))
    finetuned = generate_answers(model, tokenizer, examples, settings)

    report = CompareSftReport()
    for example, base_answer, tuned_answer in zip(examples, base, finetuned, strict=True):
        report.rows.append({
            "id": example["id"], "kind": example["kind"],
            "question": _question(example), "reference": example["messages"][-1]["content"],
            "base": base_answer, "finetuned": tuned_answer,
            "checks": {"base": check_answer(example, base_answer),
                       "finetuned": check_answer(example, tuned_answer)},
            "sources": _sources(example),
        })  # fmt: skip
    _save(report, out_dir)
    return report


def generate_answers(
    model: Any, tokenizer: Any, examples: list[dict[str, Any]], settings: SftComparisonSettings
) -> list[str]:
    """Answer each example's chat (all but its last message), greedily, in batches."""
    prompts = [
        tokenizer.apply_chat_template(
            example["messages"][:-1],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for example in examples
    ]
    # Similar lengths share a batch, so little time goes to padding
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    answers: dict[int, str] = {}
    for start in range(0, len(order), settings.batch_size):
        batch = order[start : start + settings.batch_size]
        inputs = tokenizer(
            [prompts[i] for i in batch], return_tensors="pt", padding=True, add_special_tokens=False
        ).to(model.device)
        with torch.no_grad():
            output = model.generate(
                **inputs, max_new_tokens=settings.max_new_tokens, do_sample=False
            )
        new_tokens = output[:, inputs["input_ids"].shape[1] :]
        for i, text in zip(batch, tokenizer.batch_decode(new_tokens, skip_special_tokens=True),
                           strict=True):  # fmt: skip
            answers[i] = text.strip()
        logger.info("Answered %d of %d", len(answers), len(prompts))
    return [answers[i] for i in range(len(prompts))]


def _question(example: dict[str, Any]) -> str:
    user = str(example["messages"][-2]["content"])
    return user.split("<question>")[-1].split("</question>")[0].strip()


def _sources(example: dict[str, Any]) -> str:
    user = str(example["messages"][-2]["content"])
    if "<sources>" not in user:
        return ""
    return user.split("<sources>")[1].split("</sources>")[0].strip()


def _save(report: CompareSftReport, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "answers.jsonl").open("w") as lines:
        for row in report.rows:
            lines.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out_dir / "comparison.md").write_text(format_comparison_markdown(report))


def format_comparison_markdown(report: CompareSftReport) -> str:
    """Render each question with the reference and both answers, for reading."""
    parts = ["# Base vs fine-tuned Qwen3-8B on held-out test questions\n"]
    for row in sorted(report.rows, key=lambda r: (r["kind"], r["id"])):
        parts.append(f"## {row['id']} ({row['kind']})\n\n**Q:** {row['question']}\n")
        if row["sources"]:
            parts.append(f"<details><summary>Sources</summary>\n\n{row['sources']}\n\n</details>\n")
        parts.append(f"**Reference:** {row['reference']}\n")
        for model in MODELS:
            checks = ", ".join(f"{k}: {v}" for k, v in row["checks"][model].items())
            parts.append(f"**{model}:** {row[model]}\n\n*checks: {checks}*\n")
    return "\n".join(parts)


def format_compare_summary(report: CompareSftReport, out_dir: Path) -> str:
    """Count, per kind and model, the answers that pass each check."""
    lines = [f"Base vs fine-tuned on {len(report.rows)} test questions ({out_dir})"]
    by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in report.rows:
        by_kind[row["kind"]].append(row)
    for kind, rows in sorted(by_kind.items()):
        lines.append(f"{kind} ({len(rows)} questions)")
        for model in MODELS:
            checks = [row["checks"][model] for row in rows]
            words = sum(len(row[model].split()) for row in rows) // len(rows)
            lines.append(f"  {model:<10}{_check_counts(kind, checks)}, about {words} words")
    lines.append(f"Read the answers in {out_dir / 'comparison.md'}")
    return "\n".join(lines)


def _check_counts(kind: str, checks: list[dict[str, Any]]) -> str:
    n = len(checks)
    if kind == "refusal":
        return f"refused {sum(c['refused'] for c in checks)}/{n} (should refuse all)"
    if kind == "grounded":
        return (
            f"cited {sum(c['cited'] for c in checks)}/{n}, "
            f"wrongly refused {sum(c['refused'] for c in checks)}/{n}, "
            f"made-up citations {sum(bool(c['unknown_citations']) for c in checks)}/{n}, "
            f"numbers not in sources {sum(bool(c['unbacked_numbers']) for c in checks)}/{n}"
        )
    return f"quoted numbers {sum(c['has_numbers'] for c in checks)}/{n} (should be 0)"
