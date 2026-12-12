"""Answer the answer test set with one setup and save every answer for judging.

A setup is a gateway model with or without RAG. With RAG the question goes through the chat's
own steps (reader -> router -> tools -> evidence -> answer); without it the model gets the
question alone. Answers are appended to <setup>.jsonl as they come, so a stopped run resumes.
"""

import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path

from google.api_core.exceptions import GoogleAPIError
from google.genai.errors import APIError as GeminiAPIError
from openai import APIError

from steel_slag_slm.agents.answer_citations import build_citations
from steel_slag_slm.agents.answer_writer import TextModel, write_answer
from steel_slag_slm.config import AnswerQuestion, AnswerSettings, AnswerSetup
from steel_slag_slm.llm.gateway import ReplyPiece
from steel_slag_slm.llm.prompts import PromptTemplate, load_prompt
from steel_slag_slm.llm.vertex_gemini import VertexGemini
from steel_slag_slm.pipelines.assistant_setup import Assistant, ModelChoice
from steel_slag_slm.schemas import AnswerRecord

logger = logging.getLogger(__name__)

# Failures of one question that shouldn't stop the run: the gateway, Vertex or BigQuery erroring
RECOVERABLE_ERRORS = (APIError, GeminiAPIError, GoogleAPIError)

Answerer = Callable[[str], AnswerRecord]


def _answer_text(pieces: Iterable[ReplyPiece]) -> str:
    """The answer without the model's reasoning."""
    return "".join(piece.text for piece in pieces if not piece.is_thinking).strip()


def rag_answerer(
    assistant: Assistant,
    reader_model: str,
    setup_name: str,
    setup: AnswerSetup,
    model: VertexGemini | None = None,
) -> Answerer:
    """Answer like the chat does: reader_model reads the question, setup.model writes.

    model, if given (a Vertex AI Gemini), both reads the question and writes the answer.
    setup.answer_prompt, if set, replaces the chat's answer prompt for this setup.
    """
    if model is None:
        chosen = assistant.with_models(ModelChoice(reader_model, setup.model))
    else:
        chosen = replace(assistant, reader=model, writer=model)
    if setup.answer_prompt is not None:
        chosen = replace(chosen, answer_prompt=load_prompt(setup.answer_prompt))

    def answer(question: str) -> AnswerRecord:
        prepared = chosen.prepare(question)
        text = _answer_text(
            write_answer(
                question,
                prepared.evidence,
                chosen.writer,
                chosen.answer_prompt,
                chosen.answer_settings,
            )
        )
        citations = build_citations(
            text, prepared.evidence, prepared.results, chosen.paper_citations
        )
        return AnswerRecord(
            question_id="",
            setup=setup_name,
            model=setup.model,
            rag=True,
            answer=text,
            evidence=prepared.evidence,
            tools=[call.tool for call in prepared.plan.calls],
            citations=citations,
        )

    return answer


def plain_answerer(
    model: TextModel,
    prompt: PromptTemplate,
    settings: AnswerSettings,
    setup_name: str,
    setup: AnswerSetup,
) -> Answerer:
    """Answer from the model alone: the no-sources prompt and the question, nothing else."""

    def answer(question: str) -> AnswerRecord:
        pieces = model.stream_text(
            prompt.instruction,
            prompt.render_input(question=question.strip()),
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
        )
        return AnswerRecord(
            question_id="",
            setup=setup_name,
            model=setup.model,
            rag=False,
            answer=_answer_text(pieces),
        )

    return answer


def read_answered(path: Path) -> set[str]:
    """The ids of questions already answered without error in this output file."""
    if not path.exists():
        return set()
    records = (AnswerRecord.model_validate_json(line) for line in path.read_text().splitlines())
    return {record.question_id for record in records if record.error is None}


def answer_one(
    question: AnswerQuestion, answer: Answerer, setup_name: str, setup: AnswerSetup
) -> AnswerRecord:
    """Answer one question and time it; a gateway or BigQuery failure is recorded, not raised."""
    started = time.monotonic()
    try:
        record = answer(question.question)
    except RECOVERABLE_ERRORS as error:
        logger.warning("%s failed on %s: %s", setup_name, question.id, error)
        record = AnswerRecord(
            question_id="", setup=setup_name, model=setup.model, rag=setup.rag, error=str(error)
        )
    return record.model_copy(
        update={"question_id": question.id, "seconds": round(time.monotonic() - started, 2)}
    )


def run_answer_eval(
    questions: list[AnswerQuestion],
    answer: Answerer,
    setup_name: str,
    setup: AnswerSetup,
    output_path: Path,
) -> int:
    """Answer every question not yet answered in output_path and append the records.

    Returns:
        How many questions were answered in this run (failures included).
    """
    done = read_answered(output_path)
    pending = [question for question in questions if question.id not in done]
    logger.info("%s: %d answered already, %d to go", setup_name, len(done), len(pending))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as output:
        for number, question in enumerate(pending, start=1):
            record = answer_one(question, answer, setup_name, setup)
            output.write(record.model_dump_json() + "\n")
            output.flush()  # keep every answer even if the run is stopped
            logger.info(
                "%s %d/%d %s (%.1fs)", setup_name, number, len(pending), question.id, record.seconds
            )
    return len(pending)
