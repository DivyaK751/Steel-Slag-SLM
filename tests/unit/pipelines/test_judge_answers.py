import asyncio
from pathlib import Path
from typing import Any

import pytest
from google.genai.errors import ClientError

from steel_slag_slm.agents.runner import StructuredAnswer
from steel_slag_slm.config import AnswerQuestion, RateLimitRetry, TokenPrices
from steel_slag_slm.exceptions import AgentOutputError
from steel_slag_slm.llm.prompts import load_prompt
from steel_slag_slm.pipelines import judge_answers
from steel_slag_slm.schemas import AnswerJudgement, AnswerRecord, JudgedAnswer, TokenUsage

PROMPT = load_prompt("judge_answer")
PRICES = TokenPrices(input=2.0, cached_input=0.2, output=12.0)
NO_RETRY = RateLimitRetry(attempts=0, wait_s=1)
JUDGEMENT = AnswerJudgement(
    facts=[{"fact_number": 1, "verdict": "correct"}],
    wrong_claims=[],
    unsupported_claims=[],
    refused=False,
    verdict="correct",
    reason="States the fact.",
)


def _question(question_id: str) -> AnswerQuestion:
    return AnswerQuestion(
        id=question_id, type="general", answerable=True, question="?", key_facts=["a fact"]
    )


def _record(question_id: str, answer: str = "an answer", error: str | None = None) -> AnswerRecord:
    return AnswerRecord(
        question_id=question_id, setup="raw", model="m", rag=False, answer=answer, error=error
    )


def _write(path: Path, items: list[Any]) -> None:
    path.write_text("".join(item.model_dump_json() + "\n" for item in items))


def test_judged_path_sits_next_to_the_answers() -> None:
    path = judge_answers.judged_path(Path("out/raw_qwen.jsonl"), "gemini-3.8-flash")

    assert path == Path("out/raw_qwen.judged.gemini-3.8-flash.jsonl")


def test_read_records_keeps_the_latest_answer_without_error(tmp_path: Path) -> None:
    path = tmp_path / "raw.jsonl"
    _write(path, [_record("q1", "old"), _record("q1", "new"), _record("q2", error="boom")])

    records = judge_answers.read_records(path)

    assert [(r.question_id, r.answer) for r in records] == [("q1", "new")]


def test_run_judging_skips_judged_answers_and_records_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "raw.judged.m.jsonl"
    _write(output, [JudgedAnswer(question_id="q1", setup="raw", judge_model="m")])
    usage = TokenUsage(input_tokens=1_000_000, output_tokens=0)

    async def fake_run(runner: object, message: str, schema: object) -> StructuredAnswer[Any]:
        if "bad answer" in message:
            raise AgentOutputError("no JSON", usage=usage)
        return StructuredAnswer(JUDGEMENT, usage)

    monkeypatch.setattr(judge_answers, "run_structured_with_usage", fake_run)
    records = [_record("q1"), _record("q2"), _record("q3", "bad answer"), _record("q9")]

    judged = asyncio.run(
        judge_answers.run_judging(
            [_question("q1"), _question("q2"), _question("q3")],
            records,
            runner=object(),
            prompt=PROMPT,
            judge_model="m",
            prices=PRICES,
            max_concurrency=2,
            timeout_s=5,
            retry=NO_RETRY,
            output_path=output,
        )
    )

    by_id = {item.question_id: item for item in judged}
    assert set(by_id) == {"q2", "q3"}  # q1 judged before, q9 not in the test set
    assert by_id["q2"].judgement == JUDGEMENT and by_id["q2"].cost_usd == pytest.approx(2.0)
    assert by_id["q3"].error == "no JSON" and by_id["q3"].cost_usd == pytest.approx(2.0)
    assert judge_answers.read_judged(output) == {"q1", "q2"}


def test_a_rate_limited_call_waits_and_is_tried_again(monkeypatch: pytest.MonkeyPatch) -> None:
    usage = TokenUsage(input_tokens=1_000_000, output_tokens=0)
    calls: list[str] = []
    waits: list[float] = []

    async def fake_run(runner: object, message: str, schema: object) -> StructuredAnswer[Any]:
        calls.append(message)
        if len(calls) < 3:
            raise ClientError(429, {"error": {"message": "Resource exhausted"}})
        return StructuredAnswer(JUDGEMENT, usage)

    async def fake_sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(judge_answers, "run_structured_with_usage", fake_run)
    monkeypatch.setattr(judge_answers.asyncio, "sleep", fake_sleep)

    judged = asyncio.run(
        judge_answers.judge_one(
            object(),  # type: ignore[arg-type]
            _question("q1"),
            _record("q1"),
            PROMPT,
            "m",
            PRICES,
            timeout_s=5,
            retry=RateLimitRetry(attempts=5, wait_s=60),
        )
    )

    assert judged.judgement == JUDGEMENT and judged.error is None
    assert waits == [60, 60]


def test_the_last_rate_limited_try_is_recorded_as_a_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_run(runner: object, message: str, schema: object) -> StructuredAnswer[Any]:
        raise ClientError(429, {"error": {"message": "Resource exhausted"}})

    async def fake_sleep(seconds: float) -> None:
        return None

    monkeypatch.setattr(judge_answers, "run_structured_with_usage", fake_run)
    monkeypatch.setattr(judge_answers.asyncio, "sleep", fake_sleep)

    judged = asyncio.run(
        judge_answers.judge_one(
            object(),  # type: ignore[arg-type]
            _question("q1"),
            _record("q1"),
            PROMPT,
            "m",
            PRICES,
            timeout_s=5,
            retry=RateLimitRetry(attempts=2, wait_s=1),
        )
    )

    assert judged.judgement is None and judged.error is not None
