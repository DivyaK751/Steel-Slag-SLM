"""Gemini agent that grades one saved answer against its test question's key facts."""

from google.adk.agents import LlmAgent

from steel_slag_slm.agents.runner import build_structured_agent
from steel_slag_slm.config import AnswerJudgeSettings, AnswerQuestion
from steel_slag_slm.llm.prompts import PromptTemplate
from steel_slag_slm.schemas import AnswerJudgement, AnswerRecord

JUDGE_NAME = "answer_judge"
NO_EVIDENCE = "(none: this answer was written without retrieved sources)"
NO_SOURCES = "(none: no paper answers this question)"
EMPTY_ANSWER = "(the answer is empty)"


def build_answer_judge_agent(
    settings: AnswerJudgeSettings, prompt: PromptTemplate, model: str
) -> LlmAgent:
    """Create the judge agent running on `model`, one of the models priced in settings."""
    if model not in settings.prices:
        raise ValueError(f"{model!r} is not an allowed judge; add it to answer_judge.prices")
    return build_structured_agent(
        JUDGE_NAME,
        settings.model_copy(update={"model": model}),
        prompt.instruction,
        AnswerJudgement,
    )


def _expected(question: AnswerQuestion) -> str:
    if question.answerable:
        return "The question is answerable from the papers."
    return "The question is NOT answerable: no paper answers it, or it is off-topic."


def _key_facts(question: AnswerQuestion) -> str:
    lines = [f"{number}. {fact}" for number, fact in enumerate(question.key_facts, start=1)]
    if question.expected_papers:  # a list question: the studies a full answer would name
        lines.append("Expected studies (paper id: reported value):")
        lines += [f"- {paper.paper_id}: {paper.value}" for paper in question.expected_papers]
    return "\n".join(lines)


def _gold_sources(question: AnswerQuestion) -> str:
    sources = [
        f'[{source.paper_id}, {source.location}] "{source.quote}"' for source in question.sources
    ]
    return "\n".join(sources) or NO_SOURCES


def _evidence(record: AnswerRecord) -> str:
    """The evidence the system read, with each cited label's paper id for list questions."""
    if not record.rag:
        return NO_EVIDENCE
    cited = [f"[{citation.label}] = {citation.paper_id}" for citation in record.citations]
    papers = "\n\nPapers behind the labels the answer cites:\n" + "\n".join(cited) if cited else ""
    return (record.evidence or "(the system found no evidence)") + papers


def format_judge_input(
    question: AnswerQuestion, record: AnswerRecord, prompt: PromptTemplate
) -> str:
    """The judge's message for one answer; nothing in it names the setup or model."""
    return prompt.render_input(
        question=question.question,
        expected=_expected(question),
        key_facts=_key_facts(question),
        gold_sources=_gold_sources(question),
        evidence=_evidence(record),
        answer=record.answer or EMPTY_ANSWER,
    )
