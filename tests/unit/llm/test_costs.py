import pytest

from steel_slag_slm.config import ModelPrices
from steel_slag_slm.llm.costs import estimate_cost_usd
from steel_slag_slm.schemas import TokenUsage


def test_estimate_cost_usd_bills_thinking_at_the_output_rate() -> None:
    prices = ModelPrices(input_usd_per_million=1.0, output_usd_per_million=4.0)
    usage = TokenUsage(input_tokens=1_000_000, output_tokens=250_000, thinking_tokens=250_000)
    assert estimate_cost_usd(usage, prices) == pytest.approx(1.0 + 2.0)


def test_token_usage_adds_up_field_by_field() -> None:
    total = TokenUsage(input_tokens=10, output_tokens=2, thinking_tokens=1, cached_tokens=4)
    total += TokenUsage(input_tokens=5, output_tokens=3, cached_tokens=2)
    assert total == TokenUsage(input_tokens=15, output_tokens=5, thinking_tokens=1, cached_tokens=6)


def test_cached_input_is_billed_at_its_own_rate_when_given() -> None:
    usage = TokenUsage(input_tokens=1_000_000, cached_tokens=400_000, output_tokens=0)
    prices = ModelPrices(
        input_usd_per_million=1.0, output_usd_per_million=4.0, cached_input_usd_per_million=0.1
    )

    assert estimate_cost_usd(usage, prices) == pytest.approx(0.6 + 0.04)
