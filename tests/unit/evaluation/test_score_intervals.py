import pytest

from steel_slag_slm.evaluation import score_intervals
from steel_slag_slm.evaluation.answer_scores import QuestionScore

RESAMPLES = 2000


def _scores(setup: str, values: list[float]) -> list[QuestionScore]:
    return [
        QuestionScore(setup=setup, question_id=f"q{n:02d}", type="general", verdict="-", score=v)
        for n, v in enumerate(values)
    ]


def test_bootstrap_interval_is_a_point_when_every_score_is_equal() -> None:
    assert score_intervals.bootstrap_interval([0.5] * 20, RESAMPLES, seed=0) == (0.5, 0.5)


def test_bootstrap_interval_is_the_same_for_the_same_seed() -> None:
    values = [0.0, 0.25, 0.5, 1.0, 1.0, 0.75, 0.0, 1.0]
    first = score_intervals.bootstrap_interval(values, RESAMPLES, seed=3)
    assert score_intervals.bootstrap_interval(values, RESAMPLES, seed=3) == first


def test_setup_interval_contains_the_mean() -> None:
    interval = score_intervals.setup_interval("a", _scores("a", [0.0, 1.0] * 10), RESAMPLES, seed=0)
    assert interval.questions == 20
    assert interval.low < interval.mean == 0.5 < interval.high


def test_paired_gap_is_significant_when_one_setup_always_scores_higher() -> None:
    better = _scores("better", [1.0, 0.75] * 15)
    worse = _scores("worse", [0.5, 0.25] * 15)
    gap = score_intervals.paired_gap(worse, better, RESAMPLES, seed=0)
    assert (gap.setup_a, gap.setup_b) == ("better", "worse")  # higher setup first
    assert gap.gap == pytest.approx(0.5)
    assert gap.is_significant


def test_paired_gap_is_not_significant_when_setups_trade_wins() -> None:
    a = _scores("a", [1.0, 0.0] * 10)
    b = _scores("b", [0.0, 1.0] * 10)
    gap = score_intervals.paired_gap(a, b, RESAMPLES, seed=0)
    assert gap.gap == 0
    assert gap.low < 0 < gap.high
    assert not gap.is_significant


def test_paired_gap_uses_only_shared_questions() -> None:
    a = _scores("a", [1.0, 1.0, 1.0])
    b = _scores("b", [0.0, 0.0])
    assert score_intervals.paired_gap(a, b, RESAMPLES, seed=0).questions == 2


def test_compare_setups_covers_every_pair_largest_gap_first() -> None:
    scores = {
        "high": _scores("high", [1.0] * 10),
        "mid": _scores("mid", [0.5] * 10),
        "low": _scores("low", [0.0] * 10),
        "unjudged": [],
    }
    gaps = score_intervals.compare_setups(scores, RESAMPLES, seed=0)
    assert [(g.setup_a, g.setup_b) for g in gaps] == [
        ("high", "low"),
        ("high", "mid"),
        ("mid", "low"),
    ]
