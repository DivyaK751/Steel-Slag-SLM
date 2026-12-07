import pytest

from steel_slag_slm.agents.answer_judge import (
    NO_EVIDENCE,
    NO_SOURCES,
    build_answer_judge_agent,
    format_judge_input,
)
from steel_slag_slm.config import AnswerJudgeSettings, AnswerQuestion, RateLimitRetry, TokenPrices
from steel_slag_slm.llm.prompts import load_prompt
from steel_slag_slm.schemas import AnswerRecord, Citation

PROMPT = load_prompt("judge_answer")
PRICE = TokenPrices(input=1, cached_input=0.1, output=2)
SETTINGS = AnswerJudgeSettings(
    model="gemini-3.1-pro-preview",
    temperature=0.0,
    prompt_name="judge_answer",
    max_concurrency=2,
    call_timeout_s=60,
    rate_limit_retry=RateLimitRetry(attempts=0, wait_s=1),
    prices={"gemini-3.1-pro-preview": PRICE, "gemini-3.8-flash": PRICE},
)
PAPER_QUESTION = AnswerQuestion(
    id="p10",
    type="paper_value",
    answerable=True,
    question="What PAI does carbon steel slag reach at 28 days?",
    key_facts=["pozzolanic activity index of 85% at 28 days"],
    numbers=[85],
    sources=[{"paper_id": "W3150641511", "location": "Conclusions", "quote": "The PAI is 85%."}],
)


def _record(rag: bool, **fields: object) -> AnswerRecord:
    return AnswerRecord(
        question_id="p10", setup="secret_setup", model="secret-model", rag=rag, **fields
    )


def test_judge_input_never_names_the_setup_or_model() -> None:
    text = format_judge_input(PAPER_QUESTION, _record(True, answer="85% [P1]"), PROMPT)

    assert "secret_setup" not in text and "secret-model" not in text
    assert "1. pozzolanic activity index of 85% at 28 days" in text
    assert '[W3150641511, Conclusions] "The PAI is 85%."' in text


def test_judge_input_without_rag_says_there_was_no_evidence() -> None:
    text = format_judge_input(PAPER_QUESTION, _record(False, answer="About 80%."), PROMPT)

    assert NO_EVIDENCE in text


def test_judge_input_maps_cited_labels_to_papers() -> None:
    record = _record(
        True,
        answer="Yes [S1].",
        evidence="[S1] W1 MAT-0001",
        citations=[Citation(label="S1", paper_id="W1")],
    )

    assert "[S1] = W1" in format_judge_input(PAPER_QUESTION, record, PROMPT)


def test_judge_input_lists_expected_papers_and_marks_unanswerable() -> None:
    listing = AnswerQuestion(
        id="t13",
        type="table",
        answerable=True,
        question="Which slags have over 3% V2O5?",
        key_facts=["lists studies from the expected set"],
        expected_papers=[{"paper_id": "W2982458190", "value": "20.71-24.28"}],
    )
    invented = AnswerQuestion(
        id="u01",
        type="unanswerable",
        answerable=False,
        question="What did Okonkwo (2019) find?",
        key_facts=["says no such study is in the sources"],
    )

    assert "- W2982458190: 20.71-24.28" in format_judge_input(listing, _record(False), PROMPT)
    unanswerable = format_judge_input(invented, _record(False), PROMPT)
    assert "NOT answerable" in unanswerable and NO_SOURCES in unanswerable


def test_build_agent_rejects_a_judge_without_a_price() -> None:
    with pytest.raises(ValueError, match="not an allowed judge"):
        build_answer_judge_agent(SETTINGS, PROMPT, "gemini-4-neon")

    agent = build_answer_judge_agent(SETTINGS, PROMPT, "gemini-3.8-flash")
    assert agent.model == "gemini-3.8-flash"
