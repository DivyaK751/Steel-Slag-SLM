"""95% intervals for answer-eval scores, so a gap between setups can be told apart from noise.

The test set is a sample of questions; another sample would give slightly different averages.
A bootstrap redraws the questions with replacement many times and recomputes the average each
time; the middle 95% of those averages is the interval. Gaps between two setups are paired:
each redraw uses the same questions for both, so question difficulty cancels out. A gap whose
interval excludes 0 is significant. The intervals cover only the choice of questions, not the
judge's own variability (each answer is judged once).
"""

import random
from collections.abc import Mapping, Sequence
from itertools import combinations
from statistics import mean

from pydantic import BaseModel

from steel_slag_slm.evaluation.answer_scores import QuestionScore, format_text_table

CONFIDENCE = 0.95


class SetupInterval(BaseModel):
    """One setup's average score with its 95% interval."""

    setup: str
    questions: int
    mean: float
    low: float
    high: float


class SetupGap(BaseModel):
    """How much better setup_a scores than setup_b on the questions both answered."""

    setup_a: str  # the setup with the higher average
    setup_b: str
    questions: int
    gap: float
    low: float
    high: float
    is_significant: bool  # the interval excludes 0


def bootstrap_interval(values: Sequence[float], resamples: int, seed: int) -> tuple[float, float]:
    """The middle 95% of the means of `resamples` redraws of values, with replacement."""
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(resamples))
    tail = (1 - CONFIDENCE) / 2
    return means[round(tail * (resamples - 1))], means[round((1 - tail) * (resamples - 1))]


def setup_interval(
    setup: str, scores: Sequence[QuestionScore], resamples: int, seed: int
) -> SetupInterval:
    """A setup's average score and its 95% interval over the test questions."""
    values = [score.score for score in scores]
    low, high = bootstrap_interval(values, resamples, seed)
    return SetupInterval(setup=setup, questions=len(values), mean=mean(values), low=low, high=high)


def paired_gap(
    scores_a: Sequence[QuestionScore],
    scores_b: Sequence[QuestionScore],
    resamples: int,
    seed: int,
) -> SetupGap:
    """The gap between two setups on their shared questions, higher-scoring setup first."""
    by_id_a = {score.question_id: score.score for score in scores_a}
    by_id_b = {score.question_id: score.score for score in scores_b}
    shared = sorted(by_id_a.keys() & by_id_b.keys())
    if not shared:
        raise ValueError("the two setups share no judged questions")
    differences = [by_id_a[qid] - by_id_b[qid] for qid in shared]
    setup_a, setup_b = scores_a[0].setup, scores_b[0].setup
    if mean(differences) < 0:
        differences = [-difference for difference in differences]
        setup_a, setup_b = setup_b, setup_a
    low, high = bootstrap_interval(differences, resamples, seed)
    return SetupGap(
        setup_a=setup_a,
        setup_b=setup_b,
        questions=len(shared),
        gap=mean(differences),
        low=low,
        high=high,
        is_significant=low > 0,
    )


def compare_setups(
    scores_by_setup: Mapping[str, Sequence[QuestionScore]], resamples: int, seed: int
) -> list[SetupGap]:
    """The paired gap for every pair of setups that have scores, largest gap first."""
    scored = [scores for scores in scores_by_setup.values() if scores]
    gaps = [paired_gap(a, b, resamples, seed) for a, b in combinations(scored, 2)]
    return sorted(gaps, key=lambda gap: gap.gap, reverse=True)


def format_intervals_table(intervals: Sequence[SetupInterval]) -> str:
    """A plain-text table of each setup's average and 95% interval, best first."""
    header = ["setup", "questions", "mean", "95% interval"]
    rows = [
        [item.setup, str(item.questions), f"{item.mean:.3f}", f"{item.low:.3f} to {item.high:.3f}"]
        for item in sorted(intervals, key=lambda item: item.mean, reverse=True)
    ]
    return format_text_table(header, rows)


def format_gaps_table(gaps: Sequence[SetupGap]) -> str:
    """A plain-text table of paired gaps, marking which are significant."""
    header = ["better", "than", "gap", "95% interval", "significant"]
    rows = [
        [
            gap.setup_a,
            gap.setup_b,
            f"{gap.gap:+.3f}",
            f"{gap.low:+.3f} to {gap.high:+.3f}",
            "yes" if gap.is_significant else "no",
        ]
        for gap in gaps
    ]
    return format_text_table(header, rows)
