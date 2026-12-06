"""Step C of the v2 fine-tuning data: Gemini's checked answer to each of step B's records.

Gemini answers from the record's evidence with the fine-tuned model's own prompt
(answer_question_slm), plus sft_answer_target, which asks for a complete, faithful answer.
Code checks it, then a judge reviews what code cannot. An answer with problems is rewritten
with them listed, up to max_attempts; one still failing is kept as "dropped", so the run
can report why. The training example (step E) keeps only the answer prompt, the question,
the evidence and a kept answer.
"""

import hashlib
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from steel_slag_slm.agents.answer_writer import cited_labels
from steel_slag_slm.agents.training_answer import (
    AnswerPrompts,
    TextWriter,
    judge_answer,
    write_answer_text,
)
from steel_slag_slm.config import SftAnswerSettings
from steel_slag_slm.evaluation.slm_answer_checks import check_answer, cited_evidence, tidy_answer
from steel_slag_slm.llm.gateway import JsonModel
from steel_slag_slm.pipelines.jsonl_records import write_records

_KEPT_FIELDS = ("id", "paper_id", "question", "angle", "scope", "variant", "key_in_evidence")


@dataclass(frozen=True, slots=True)
class Attempt:
    """One written answer and the problems found in it (none: it is kept)."""

    answer: str
    problems: list[str]
    confidence: str | None = None
    unbacked_numbers: list[str] = field(default_factory=list)


def answer_with_checks(
    question: str,
    evidence: str,
    writer: TextWriter,
    judge: JsonModel,
    prompts: AnswerPrompts,
    temperature: float,
    max_attempts: int,
) -> list[Attempt]:
    """Every attempt at the answer, in order; the last one is kept if it has no problems.

    The judge reviews only answers that pass the code checks: those problems are certain.
    It reads only the evidence the answer cites, which halves its cost.
    """
    attempts: list[Attempt] = []
    while len(attempts) < max_attempts:
        previous = (attempts[-1].answer, attempts[-1].problems) if attempts else None
        answer = tidy_answer(
            write_answer_text(question, evidence, writer, prompts, temperature, previous)
        )
        checks = check_answer(answer, evidence)
        problems = checks.problems or judge_answer(
            question,
            cited_evidence(evidence, cited_labels(answer)),
            answer,
            checks.unbacked_numbers,
            judge,
            prompts.judge,
        )
        attempts.append(Attempt(answer, problems, checks.confidence, checks.unbacked_numbers))
        if not problems:
            break
    return attempts


def answer_record(evidence_record: dict[str, Any], attempts: Sequence[Attempt]) -> dict[str, Any]:
    """The answer record for step B's record: the final answer, and why earlier ones failed."""
    final = attempts[-1]
    return {key: evidence_record.get(key) for key in _KEPT_FIELDS} | {
        "status": "dropped" if final.problems else "kept",
        "attempts": len(attempts),
        "answer": final.answer,
        "problems": final.problems,
        "confidence": final.confidence,
        "words": len(final.answer.split()),
        "unbacked_numbers": final.unbacked_numbers,
        "rejected": [{"answer": a.answer, "problems": a.problems} for a in attempts[:-1]],
    }


def run_sft_answers(
    evidence_records: Sequence[dict[str, Any]],
    answer: Callable[[str, str], list[Attempt]],
    settings: SftAnswerSettings,
    over_budget: Callable[[], bool] = lambda: False,
) -> Counter[str]:
    """Answer each record and append the result to <output_dir>/<paper_id>.jsonl.

    answer(question, evidence) gives the attempts. A record that fails (model error), or
    comes up once over_budget() is true, is left out, so the next run does it.
    """

    def build(record: dict[str, Any]) -> dict[str, Any]:
        return answer_record(record, answer(record["question"], record["evidence"]))

    return write_records(
        evidence_records,
        build,
        lambda record: record["id"],
        settings.output_dir,
        settings.concurrency,
        over_budget,
    )


def select_records(
    records: Sequence[dict[str, Any]], limit: int | None, always: Sequence[str] = ()
) -> list[dict[str, Any]]:
    """At most limit records: every one whose angle is in always, then the rest in a fixed
    pseudo-random order (a hash of the ID), so the choice is the same on every run."""
    if limit is None:
        return list(records)

    def order(record: dict[str, Any]) -> tuple[bool, str]:
        return record["angle"] not in always, hashlib.sha256(record["id"].encode()).hexdigest()

    return sorted(records, key=order)[:limit]


def _median(values: Sequence[int]) -> int:
    return sorted(values)[len(values) // 2] if values else 0


def summarize_answers(records: Sequence[dict[str, Any]]) -> list[str]:
    """Report lines: how many answers were kept, their length by angle, and why others failed."""
    kept = [r for r in records if r["status"] == "kept"]
    rewritten = sum(r["attempts"] > 1 for r in kept)
    lines = [
        f"{len(records)} answers: {len(kept)} kept ({rewritten} after a rewrite), "
        f"{len(records) - len(kept)} dropped"
    ]
    for group_key in ("angle", "variant"):
        for value in sorted({r[group_key] for r in records}):
            group = [r for r in records if r[group_key] == value]
            ok = [r for r in group if r["status"] == "kept"]
            lines.append(
                f"  {value:9s} kept {len(ok)}/{len(group)}, "
                f"median {_median([r['words'] for r in ok])} words"
            )
    levels = Counter(r["confidence"] for r in kept)
    lines.append("confidence: " + ", ".join(f"{k} {v}" for k, v in sorted(levels.items())))
    first_problems = Counter(
        problem.split(":")[0]
        for r in records
        for problem in (r["rejected"][0]["problems"] if r["rejected"] else r["problems"])
    )
    if first_problems:
        lines.append(
            "problems in first answers: "
            + ", ".join(f"{k} {v}" for k, v in first_problems.most_common())
        )
    return lines
