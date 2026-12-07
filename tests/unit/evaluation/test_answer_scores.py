from typing import Literal

import pytest

from steel_slag_slm.config import AnswerQuestion, AnswerQuestionType, AnswerScoring, PartialScore
from steel_slag_slm.evaluation import answer_scores
from steel_slag_slm.schemas import AnswerJudgement, FactJudgement, FactVerdict, JudgedAnswer

Overall = Literal["correct", "partial", "incorrect"]
SCORING = AnswerScoring(
    wrong_claim_penalty=0.25,
    partial_scores=[
        PartialScore(min_coverage=0.66, score=0.75),
        PartialScore(min_coverage=0.4, score=0.5),
        PartialScore(min_coverage=0.0, score=0.25),
    ],
)


def _question(
    question_id: str = "q1",
    answerable: bool = True,
    facts: int = 3,
    type_: AnswerQuestionType = "general",
) -> AnswerQuestion:
    return AnswerQuestion(
        id=question_id,
        type=type_,
        answerable=answerable,
        question="?",
        key_facts=[f"fact {n}" for n in range(1, facts + 1)],
    )


def _judgement(
    facts: list[FactVerdict], verdict: Overall = "partial", wrong_claims: list[str] | None = None
) -> AnswerJudgement:
    return AnswerJudgement(
        facts=[FactJudgement(fact_number=n, verdict=v) for n, v in enumerate(facts, start=1)],
        wrong_claims=wrong_claims or [],
        unsupported_claims=[],
        refused=False,
        verdict=verdict,
        reason="",
    )


def test_all_needed_facts_correct_scores_one_and_extras_are_ignored() -> None:
    judgement = _judgement(["correct", "correct", "not_needed"])

    assert answer_scores.score_answer(_question(), judgement, SCORING) == 1.0


@pytest.mark.parametrize(
    ("facts", "expected"),
    [
        (["correct", "correct", "missing"], 0.75),  # misses a small part
        (["correct", "partly", "partly"], 0.75),  # coverage 2/3
        (["correct", "missing"], 0.5),  # half
        (["correct", "missing", "missing"], 0.25),  # skips most
        (["partly", "missing", "wrong"], 0.25),
        (["missing", "wrong", "missing"], 0.0),  # nothing right
    ],
)
def test_partial_answers_score_by_how_much_they_cover(
    facts: list[FactVerdict], expected: float
) -> None:
    question = _question(facts=len(facts))

    assert answer_scores.score_answer(question, _judgement(facts), SCORING) == expected


def test_a_wrong_claim_costs_the_penalty_but_never_goes_below_zero() -> None:
    right = _judgement(["correct", "correct", "correct"], wrong_claims=["30 MPa"])
    low = _judgement(["correct", "missing", "missing"], wrong_claims=["30 MPa"])

    assert answer_scores.score_answer(_question(), right, SCORING) == 0.75
    assert answer_scores.score_answer(_question(), low, SCORING) == 0.0


def test_a_wrong_side_detail_in_a_correct_answer_costs_nothing() -> None:
    judgement = _judgement(["correct", "correct", "correct"], "correct", ["side detail"])

    assert answer_scores.score_answer(_question(), judgement, SCORING) == 1.0


def test_a_fact_the_judge_skipped_counts_as_missing() -> None:
    judgement = _judgement(["correct"])  # facts 2 and 3 not graded

    assert answer_scores.score_answer(_question(), judgement, SCORING) == 0.25


def test_partial_scores_must_run_from_high_coverage_down_to_zero() -> None:
    with pytest.raises(ValueError, match="highest min_coverage"):
        AnswerScoring(
            wrong_claim_penalty=0.25,
            partial_scores=[PartialScore(min_coverage=0.4, score=0.5)],
        )


@pytest.mark.parametrize(("verdict", "expected"), [("correct", 1.0), ("partial", 0.5)])
def test_unanswerable_score_comes_from_the_verdict(verdict: Overall, expected: float) -> None:
    question = _question(answerable=False, facts=1, type_="unanswerable")
    judgement = _judgement(["wrong"], verdict=verdict, wrong_claims=["made up"])

    assert answer_scores.score_answer(question, judgement, SCORING) == expected


def test_score_setup_skips_unjudged_questions_and_summarizes_per_type() -> None:
    questions = [
        _question("q1"),
        _question("q2"),
        _question("u1", answerable=False, facts=1, type_="unanswerable"),
    ]
    judged = [
        JudgedAnswer(
            question_id="q1",
            setup="raw",
            judge_model="m",
            judgement=_judgement(["correct"] * 3, verdict="correct"),
        ),
        JudgedAnswer(
            question_id="u1",
            setup="raw",
            judge_model="m",
            judgement=_judgement(["wrong"], verdict="incorrect"),
        ),
    ]

    scores = answer_scores.score_setup(questions, judged, SCORING)
    summary = answer_scores.summarize_setup("raw", scores, total=len(questions))

    assert [s.question_id for s in scores] == ["q1", "u1"]
    assert summary.judged == 2
    assert summary.overall == pytest.approx(0.5)
    assert summary.by_type == {"general": 1.0, "unanswerable": 0.0}
    assert summary.verdicts == {"correct": 1, "partial": 0, "incorrect": 1}


def test_scores_table_lists_each_setup_with_a_dash_for_missing_types() -> None:
    summary = answer_scores.SetupScores(
        setup="raw_qwen",
        judged=1,
        total=100,
        overall=0.5,
        by_type={"general": 0.5},
        verdicts={"correct": 0, "partial": 1, "incorrect": 0},
    )

    lines = answer_scores.format_scores_table([summary]).splitlines()

    assert lines[0].split()[:3] == ["setup", "judged", "overall"]
    assert lines[1].split()[:4] == ["raw_qwen", "1/100", "0.50", "-"]
