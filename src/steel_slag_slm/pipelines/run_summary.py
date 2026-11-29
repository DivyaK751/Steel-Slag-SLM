"""Format the outcome counts that pipeline runs print at the end."""

from collections import Counter
from collections.abc import Sequence


def count_lines(outcomes: Counter[str], labels: Sequence[tuple[str, str]]) -> list[str]:
    """One indented line per labelled outcome that happened; zero counts are left out."""
    counted = [f"  {outcomes[key]:>5}  {label}" for key, label in labels if outcomes[key]]
    return counted or ["      0"]
