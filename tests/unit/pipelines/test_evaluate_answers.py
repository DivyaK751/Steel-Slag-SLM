from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from google.api_core.exceptions import ServiceUnavailable

from steel_slag_slm.config import (
    BASE_CONFIG_PATH,
    AnswerQuestion,
    AnswerSettings,
    AnswerSetup,
    load_answer_eval_settings,
)
from steel_slag_slm.llm.gateway import ReplyPiece
from steel_slag_slm.llm.prompts import PromptTemplate, load_prompt
from steel_slag_slm.pipelines.evaluate_answers import (
    answer_one,
    plain_answerer,
    read_answered,
    run_answer_eval,
)
from steel_slag_slm.schemas import AnswerRecord

SETTINGS = AnswerSettings(prompt_name="answer_without_sources", temperature=0.2, max_tokens=None)
PROMPT = PromptTemplate(
    name="plain",
    version=1,
    description="test",
    instruction="Answer from general knowledge.",
    input_template="{question}",
    variables=("question",),
)
SETUP = AnswerSetup(model="qwen3-8b", rag=False)


def _question(question_id: str) -> AnswerQuestion:
    return AnswerQuestion(
        id=question_id,
        type="general",
        answerable=True,
        question=f"Question {question_id}?",
        key_facts=["a fact"],
    )


class _FakeModel:
    """Streams fixed pieces and records the prompts it was sent."""

    def __init__(self, pieces: list[ReplyPiece]) -> None:
        self.pieces = pieces
        self.calls: list[dict[str, Any]] = []

    def stream_text(
        self,
        system: str,
        user: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[ReplyPiece]:
        self.calls.append({"system": system, "user": user, "temperature": temperature})
        yield from self.pieces


def _record(question_id: str, error: str | None = None) -> AnswerRecord:
    return AnswerRecord(question_id=question_id, setup="raw", model="m", rag=False, error=error)


def test_plain_answerer_sends_only_the_question_and_drops_reasoning() -> None:
    model = _FakeModel([ReplyPiece("thinking...", is_thinking=True), ReplyPiece(" Free lime. ")])
    answer = plain_answerer(model, PROMPT, SETTINGS, "raw_qwen", SETUP)

    record = answer("  Why does slag expand?  ")

    assert record.answer == "Free lime."
    assert record.evidence == "" and not record.rag
    assert model.calls == [
        {"system": PROMPT.instruction, "user": "Why does slag expand?", "temperature": 0.2}
    ]


def test_answer_one_records_a_service_failure_instead_of_raising() -> None:
    def failing(question: str) -> AnswerRecord:
        raise ServiceUnavailable("gateway down")

    record = answer_one(_question("q1"), failing, "raw_qwen", SETUP)

    assert record.question_id == "q1"
    assert record.error is not None and "gateway down" in record.error


def test_read_answered_skips_failed_records(tmp_path: Path) -> None:
    path = tmp_path / "raw.jsonl"
    path.write_text(
        _record("q1").model_dump_json() + "\n" + _record("q2", "boom").model_dump_json()
    )

    assert read_answered(path) == {"q1"}
    assert read_answered(tmp_path / "missing.jsonl") == set()


def test_run_answer_eval_resumes_and_retries_failures(tmp_path: Path) -> None:
    path = tmp_path / "raw.jsonl"
    path.write_text(
        _record("q1").model_dump_json() + "\n" + _record("q2", "boom").model_dump_json() + "\n"
    )
    asked: list[str] = []

    def answer(question: str) -> AnswerRecord:
        asked.append(question)
        return _record("")

    count = run_answer_eval(
        [_question("q1"), _question("q2"), _question("q3")], answer, "raw", SETUP, path
    )

    assert count == 2
    assert asked == ["Question q2?", "Question q3?"]
    assert read_answered(path) == {"q1", "q2", "q3"}


def test_an_answer_prompt_needs_a_rag_setup() -> None:
    assert AnswerSetup(model="m", rag=True, answer_prompt="answer_question_slm").answer_prompt

    with pytest.raises(ValueError, match="only to RAG setups"):
        AnswerSetup(model="m", rag=False, answer_prompt="answer_question_slm")


def test_every_eval_setup_names_a_served_model_and_an_existing_prompt() -> None:
    gateway = yaml.safe_load(BASE_CONFIG_PATH.read_text())["llm_gateway"]["models"]  # no .env
    for name, setup in load_answer_eval_settings().setups.items():
        assert setup.vertex or setup.model in gateway, name
        if setup.answer_prompt is not None:
            assert load_prompt(setup.answer_prompt).name == setup.answer_prompt
