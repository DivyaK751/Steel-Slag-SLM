"""Grade one setup's saved answers with a Gemini judge and save every judgement.

Judgements are appended to <setup>.judged.<judge model>.jsonl next to the answers as each one
finishes, so a stopped run resumes. Scoring the judgements is a separate step.
"""

import asyncio
import logging
from collections.abc import Sequence
from pathlib import Path

from google.adk.runners import Runner
from google.genai.errors import APIError

from steel_slag_slm.agents.answer_judge import format_judge_input
from steel_slag_slm.agents.runner import (
    StructuredAnswer,
    gather_bounded,
    run_structured_with_usage,
)
from steel_slag_slm.config import AnswerQuestion, RateLimitRetry, TokenPrices
from steel_slag_slm.exceptions import AgentOutputError
from steel_slag_slm.llm.pricing import gemini_cost_usd
from steel_slag_slm.llm.prompts import PromptTemplate
from steel_slag_slm.schemas import AnswerJudgement, AnswerRecord, JudgedAnswer, TokenUsage

logger = logging.getLogger(__name__)

# Failures of one judgement that shouldn't stop the run; it is retried on the next run
_PER_CALL_ERRORS = (AgentOutputError, APIError, TimeoutError)


def judged_path(answers_path: Path, judge_model: str) -> Path:
    """Where the judgements of one answers file by one judge model go."""
    return answers_path.with_name(f"{answers_path.stem}.judged.{judge_model}.jsonl")


def read_records(answers_path: Path) -> list[AnswerRecord]:
    """The answers saved without error, the last one kept when a question appears twice."""
    records = [
        AnswerRecord.model_validate_json(line) for line in answers_path.read_text().splitlines()
    ]
    latest = {record.question_id: record for record in records if record.error is None}
    return list(latest.values())


def read_judgements(path: Path) -> list[JudgedAnswer]:
    """The judgements saved without error, the last one kept when a question appears twice."""
    if not path.exists():
        return []
    judged = (JudgedAnswer.model_validate_json(line) for line in path.read_text().splitlines())
    latest = {item.question_id: item for item in judged if item.error is None}
    return list(latest.values())


def read_judged(path: Path) -> set[str]:
    """The question ids already judged without error in this judgements file."""
    return {item.question_id for item in read_judgements(path)}


async def _judge_call(
    runner: Runner, message: str, timeout_s: float, retry: RateLimitRetry, name: str
) -> StructuredAnswer[AnswerJudgement]:
    """One judge call, tried again after a wait while Gemini answers 429 (quota used up)."""
    for attempt in range(1, retry.attempts + 1):
        try:
            return await asyncio.wait_for(
                run_structured_with_usage(runner, message, AnswerJudgement), timeout_s
            )
        except APIError as error:
            if error.code != 429:
                raise
            logger.info(
                "Rate limited judging %s, waiting %.0f s (retry %d of %d)",
                name,
                retry.wait_s,
                attempt,
                retry.attempts,
            )
            await asyncio.sleep(retry.wait_s)
    return await asyncio.wait_for(
        run_structured_with_usage(runner, message, AnswerJudgement), timeout_s
    )


async def judge_one(
    runner: Runner,
    question: AnswerQuestion,
    record: AnswerRecord,
    prompt: PromptTemplate,
    judge_model: str,
    prices: TokenPrices,
    timeout_s: float,
    retry: RateLimitRetry,
) -> JudgedAnswer:
    """Judge one answer; a failed call is recorded with what it still cost, not raised."""
    message = format_judge_input(question, record, prompt)
    base = JudgedAnswer(question_id=question.id, setup=record.setup, judge_model=judge_model)
    try:
        answer = await _judge_call(
            runner, message, timeout_s, retry, f"{record.setup}/{question.id}"
        )
    except _PER_CALL_ERRORS as error:
        usage = error.usage if isinstance(error, AgentOutputError) else None
        usage = usage or TokenUsage()
        logger.warning("Judging %s/%s failed: %s", record.setup, question.id, error)
        return base.model_copy(
            update={
                "error": str(error) or type(error).__name__,
                "usage": usage,
                "cost_usd": gemini_cost_usd(usage, prices),
            }
        )
    return base.model_copy(
        update={
            "judgement": answer.result,
            "usage": answer.usage,
            "cost_usd": gemini_cost_usd(answer.usage, prices),
        }
    )


async def run_judging(
    questions: Sequence[AnswerQuestion],
    records: Sequence[AnswerRecord],
    runner: Runner,
    prompt: PromptTemplate,
    judge_model: str,
    prices: TokenPrices,
    max_concurrency: int,
    timeout_s: float,
    retry: RateLimitRetry,
    output_path: Path,
) -> list[JudgedAnswer]:
    """Judge every answer of a known question not yet judged in output_path; append each."""
    by_id = {question.id: question for question in questions}
    done = read_judged(output_path)
    pending = [r for r in records if r.question_id in by_id and r.question_id not in done]
    logger.info("Judging %d answers with %s (%d done before)", len(pending), judge_model, len(done))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("a", encoding="utf-8") as output:

        async def judge_and_save(record: AnswerRecord) -> JudgedAnswer:
            judged = await judge_one(
                runner,
                by_id[record.question_id],
                record,
                prompt,
                judge_model,
                prices,
                timeout_s,
                retry,
            )
            output.write(judged.model_dump_json() + "\n")  # one event loop: writes never overlap
            output.flush()
            return judged

        results = await gather_bounded(pending, judge_and_save, max_concurrency)
    for result in results:
        if isinstance(result, Exception):
            raise result  # judge_one records expected failures, so this is a bug
    return [result for result in results if isinstance(result, JudgedAnswer)]
