import asyncio
from typing import Any

import pytest

from steel_slag_slm.agents import question_writer
from steel_slag_slm.agents.runner import StructuredAnswer
from steel_slag_slm.exceptions import AgentOutputError
from steel_slag_slm.llm.prompts import PromptTemplate
from steel_slag_slm.schemas import SearchQuestion, TokenUsage

PROMPT = PromptTemplate(
    "p",
    1,
    "d",
    "instruction",
    "{paper_title}|{section}|{kind}|{passage}",
    ("paper_title", "section", "kind", "passage"),
)
PASSAGE = question_writer.PassageToAsk(
    paper_title="Hot-stage carbonation of BOF slag",
    section="",
    kind="table",
    passage="Table 3. Elements\x0c\n| Ca | 35.3 |",
)
USAGE = TokenUsage(input_tokens=300, output_tokens=50)


def _answer_with(monkeypatch: pytest.MonkeyPatch, answer: SearchQuestion | Exception) -> list[str]:
    """Answer every call with answer (or raise it); return the messages sent."""
    sent: list[str] = []

    async def fake_run(_runner: object, message: str, _schema: object) -> Any:
        sent.append(message)
        if isinstance(answer, Exception):
            raise answer
        return StructuredAnswer(answer, USAGE)

    monkeypatch.setattr(question_writer, "run_structured_with_usage", fake_run)
    return sent


def _write(timeout_s: float = 5) -> question_writer.WrittenQuestion:
    return asyncio.run(
        question_writer.write_question(object(), PROMPT, PASSAGE, timeout_s)  # type: ignore[arg-type]
    )


def test_write_question_sends_the_passage_without_control_characters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer = SearchQuestion(question="What calcium content did BOF slag have?", answer="35.3")
    sent = _answer_with(monkeypatch, answer)

    written = _write()

    assert sent == [
        "Hot-stage carbonation of BOF slag|(none)|table|Table 3. Elements\n| Ca | 35.3 |"
    ]
    assert written == question_writer.WrittenQuestion(answer, USAGE)


def test_write_question_gives_no_question_for_a_malformed_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _answer_with(monkeypatch, AgentOutputError("bad JSON", "{", usage=USAGE))

    written = _write()

    assert written.question is None
    assert written.usage == USAGE
    assert written.problem == "bad JSON"


def test_write_question_gives_no_question_when_gemini_is_too_slow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def slow_run(*_args: object) -> Any:
        await asyncio.sleep(1)

    monkeypatch.setattr(question_writer, "run_structured_with_usage", slow_run)

    written = _write(timeout_s=0.01)

    assert written.question is None
    assert written.problem == "no answer within 0.01 s"
