"""Gemini's fine-tuning answers: write one from the evidence (or rewrite it with the problems
found in it), and have a judge review it for what code cannot check.
"""

from dataclasses import dataclass
from typing import Any, Protocol

from steel_slag_slm.llm.gateway import JsonModel
from steel_slag_slm.llm.prompts import PromptTemplate

_PROBLEM_KINDS = [
    "unsupported",
    "wrong_value",
    "missing_part",
    "gap_not_stated",
    "background",
    "confidence",
    "other",
]
JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "problems": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": _PROBLEM_KINDS},
                    "detail": {"type": "string"},
                },
                "required": ["kind", "detail"],
            },
        }
    },
    "required": ["problems"],
}


class TextWriter(Protocol):
    """A model that writes plain text (VertexJsonModel, or a fake in tests)."""

    def complete_text(self, system: str, user: str, temperature: float = 0.0) -> str: ...


@dataclass(frozen=True, slots=True)
class AnswerPrompts:
    """The model's own prompt, what is added while Gemini writes, the rewrite and the judge."""

    answer: PromptTemplate  # answer_question_slm: the fine-tuned model's prompt
    target: PromptTemplate  # sft_answer_target: appended to the system message
    revision: PromptTemplate  # sft_answer_revision: appended to a rewrite's user message
    judge: PromptTemplate  # judge_sft_answer


def write_answer_text(
    question: str,
    evidence: str,
    writer: TextWriter,
    prompts: AnswerPrompts,
    temperature: float,
    previous: tuple[str, list[str]] | None = None,
) -> str:
    """Gemini's answer from the evidence, written with the model's prompt plus the target's.

    previous, if given, is an earlier answer and its problems, to be fixed in this one.
    """
    system = f"{prompts.answer.instruction.rstrip()}\n\n{prompts.target.instruction}"
    user = prompts.answer.render_input(question=question.strip(), evidence=evidence.strip())
    if previous:
        answer, problems = previous
        user += prompts.revision.render_input(
            answer=answer, problems="\n".join(f"- {problem}" for problem in problems)
        )
    return writer.complete_text(system, user, temperature)


def judge_answer(
    question: str,
    evidence: str,
    answer: str,
    unbacked_numbers: list[str],
    judge: JsonModel,
    prompt: PromptTemplate,
) -> list[str]:
    """The judge's problems with the answer, as "kind: detail" lines."""
    reply = judge.complete_json(
        prompt.instruction,
        prompt.render_input(
            question=question,
            evidence=evidence,
            answer=answer,
            unbacked_numbers=", ".join(unbacked_numbers) or "(none)",
        ),
        JUDGE_SCHEMA,
    )
    return [f"{p['kind']}: {p['detail']}" for p in reply.get("problems", [])]
