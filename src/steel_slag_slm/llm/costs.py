"""Turn token counts into an estimated price."""

from steel_slag_slm.config import ModelPrices
from steel_slag_slm.schemas import TokenUsage

TOKENS_PER_MILLION = 1_000_000


def estimate_cost_usd(usage: TokenUsage, prices: ModelPrices) -> float:
    """Estimate what the tokens cost; thinking tokens are billed at the output rate, and cached
    input at the cached rate when one is given."""
    billed_output = usage.output_tokens + usage.thinking_tokens
    cached_rate = prices.cached_input_usd_per_million
    cached = usage.cached_tokens if cached_rate is not None else 0
    return (
        (usage.input_tokens - cached) * prices.input_usd_per_million
        + cached * (cached_rate or 0.0)
        + billed_output * prices.output_usd_per_million
    ) / TOKENS_PER_MILLION
