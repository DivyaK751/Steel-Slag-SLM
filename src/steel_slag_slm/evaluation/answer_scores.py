"""Turn the answer judge's verdicts into a 0-1 score per question and averages per setup.

Answerable questions score the average of their key facts (correct 1, partly 0.5, missing or
wrong 0), minus a penalty when the answer also makes a wrong claim. Unanswerable questions have
no facts to look up, so they score the judge's overall verdict (correct 1, partial 0.5,
incorrect 0). Every question lands on the same 0-1 scale and counts in the overall average.
"""

from collections import Counter
from collections.abc import Sequence
from statistics import mean
from typing import get_args

from pydantic import BaseModel

from steel_slag_slm.config import AnswerQuestion, AnswerQuestionType
from steel_slag_slm.schemas import AnswerJudgement, JudgedAnswer

FACT_POINTS = {"correct": 1.0, "partly": 0.5, "missing": 0.0, "wrong": 0.0}
VERDICT_POINTS = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}
QUESTION_TYPES: tuple[str, ...] = get_args(AnswerQuestionType)
VERDICTS = tuple(VERDICT_POINTS)


class QuestionScore(BaseModel):
    """One setup's score on one question."""

    setup: str
    question_id: str
    type: AnswerQuestionType
    verdict: str
    score: float


class SetupScores(BaseModel):
    """One setup's averages over the questions the judge graded."""

    setup: str
    judged: int  # questions with a judgement
    total: int  # questions in the test set
    overall: float | None  # None when nothing was judged
    by_type: dict[str, float]
    verdicts: dict[str, int]


def score_answer(
    question: AnswerQuestion, judgement: AnswerJudgement, wrong_claim_penalty: float
) -> float:
    """Score one judged answer from 0 to 1."""
    if not question.answerable:
        return VERDICT_POINTS[judgement.verdict]
    verdict_by_number = {fact.fact_number: fact.verdict for fact in judgement.facts}
    # A fact the judge skipped counts as missing
    points = [
        FACT_POINTS[verdict_by_number.get(number, "missing")]
        for number in range(1, len(question.key_facts) + 1)
    ]
    penalty = wrong_claim_penalty if judgement.wrong_claims else 0.0
    return max(0.0, mean(points) - penalty)


def score_setup(
    questions: Sequence[AnswerQuestion],
    judged: Sequence[JudgedAnswer],
    wrong_claim_penalty: float,
) -> list[QuestionScore]:
    """Score every successful judgement of a known question, in test-set order."""
    by_id = {item.question_id: item for item in judged if item.judgement is not None}
    scores = []
    for question in questions:
        item = by_id.get(question.id)
        if item is None or item.judgement is None:
            continue
        scores.append(
            QuestionScore(
                setup=item.setup,
                question_id=question.id,
                type=question.type,
                verdict=item.judgement.verdict,
                score=score_answer(question, item.judgement, wrong_claim_penalty),
            )
        )
    return scores


def summarize_setup(setup: str, scores: Sequence[QuestionScore], total: int) -> SetupScores:
    """Average the scores overall and per question type, and count the verdicts."""
    by_type = {
        question_type: mean(s.score for s in scores if s.type == question_type)
        for question_type in QUESTION_TYPES
        if any(s.type == question_type for s in scores)
    }
    counts = Counter(s.verdict for s in scores)
    return SetupScores(
        setup=setup,
        judged=len(scores),
        total=total,
        overall=mean(s.score for s in scores) if scores else None,
        by_type=by_type,
        verdicts={verdict: counts[verdict] for verdict in VERDICTS},
    )


def _cell(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def format_scores_table(summaries: Sequence[SetupScores]) -> str:
    """A plain-text table: one row per setup, overall and per-type averages, verdict counts."""
    header = ["setup", "judged", "overall", *QUESTION_TYPES, *VERDICTS]
    rows = [
        [
            summary.setup,
            f"{summary.judged}/{summary.total}",
            _cell(summary.overall),
            *(_cell(summary.by_type.get(question_type)) for question_type in QUESTION_TYPES),
            *(str(summary.verdicts[verdict]) for verdict in VERDICTS),
        ]
        for summary in summaries
    ]
    widths = [max(len(row[i]) for row in [header, *rows]) for i in range(len(header))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in [header, *rows]
    )
