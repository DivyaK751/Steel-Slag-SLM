"""Step E of the v2 fine-tuning data: kept answers and small talk as chat examples.

Each example is what the served model gets and should write: answer_question_slm's
instruction as the system message, the question with its evidence as the user message,
and Gemini's checked answer. Answers with headings or LaTeX are left out (the prompt asks
for plain prose). Whole papers go to val, by a hash of the paper ID, so val loss measures
answers about papers the model never trained on; small talk is split by message.
"""

import hashlib
import json
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from steel_slag_slm.llm.prompts import PromptTemplate

_HEADING = re.compile(r"^#{1,6} ", re.MULTILINE)
_LATEX = re.compile(r"\\(?:frac|times|text|mathrm|cdot|approx|left|right)\b|\$\$")


def is_plain(answer: str) -> bool:
    """Whether the answer has no markdown headings and no LaTeX."""
    return not _HEADING.search(answer) and not _LATEX.search(answer)


def example_kind(answer: dict[str, Any], evidence: dict[str, Any]) -> str:
    """What the example teaches: table, key_in, paper_out or small_talk."""
    if answer.get("kind") in ("chat", "off_topic"):
        return "small_talk"
    if evidence.get("source") == "table":
        return "table"
    return str(evidence["variant"])


def in_val(group: str, val_percent: int) -> bool:
    """Whether a paper (or a small-talk message) is held out for val.

    The hash is salted: paper_split already sorts papers by the plain hash, so every
    training paper would land above val_percent.
    """
    digest = hashlib.sha256(f"sft_v2_val:{group}".encode()).hexdigest()
    return int(digest, 16) % 100 < val_percent


def chat_example(
    prompt: PromptTemplate, question: str, evidence: str, answer: str, kind: str, example_id: str
) -> dict[str, Any]:
    """One training example in the layout train-sft reads."""
    user = prompt.render_input(question=question.strip(), evidence=evidence.strip())
    return {
        "id": example_id,
        "kind": kind,
        "messages": [
            {"role": "system", "content": prompt.instruction},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer.strip()},
        ],
    }


def build_examples(
    answers: Sequence[dict[str, Any]],
    evidence_records: Sequence[dict[str, Any]],
    small_talk: Sequence[dict[str, Any]],
    prompt: PromptTemplate,
    val_percent: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter[str]]:
    """Train and val examples, and how many answers were left out and why."""
    evidence_by_id = {r["id"]: r for r in evidence_records if r.get("status") == "ok"}
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    left_out: Counter[str] = Counter()
    for answer in answers:
        if answer["status"] != "kept":
            left_out["dropped by the checks"] += 1
            continue
        if not is_plain(answer["answer"]):
            left_out["headings or LaTeX"] += 1
            continue
        evidence = evidence_by_id.get(answer["id"])
        if evidence is None:
            left_out["no evidence record"] += 1
            continue
        kind = example_kind(answer, evidence)
        example = chat_example(
            prompt, answer["question"], evidence["evidence"], answer["answer"], kind, answer["id"]
        )
        (val if in_val(answer["paper_id"], val_percent) else train).append(example)
    for record in small_talk:
        if record["status"] != "kept":
            left_out["dropped by the checks"] += 1
            continue
        example = chat_example(
            prompt,
            record["question"],
            record["evidence"],
            record["answer"],
            "small_talk",
            record["id"],
        )
        (val if in_val(record["id"], val_percent) else train).append(example)
    return train, val, left_out


def write_split(path: Path, examples: Sequence[dict[str, Any]]) -> None:
    """Write one split, one example per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in examples), encoding="utf-8"
    )


def summarize_examples(
    train: Sequence[dict[str, Any]], val: Sequence[dict[str, Any]], left_out: Counter[str]
) -> list[str]:
    """Report lines: examples per kind in each split, and what was left out."""
    lines = [f"{len(train)} train and {len(val)} val examples"]
    train_kinds = Counter(e["kind"] for e in train)
    val_kinds = Counter(e["kind"] for e in val)
    for kind in sorted(train_kinds | val_kinds):
        lines.append(f"  {kind:<11} train {train_kinds[kind]:>5}  val {val_kinds[kind]:>4}")
    if left_out:
        lines.append("left out: " + ", ".join(f"{k} {v}" for k, v in left_out.most_common()))
    return lines
