"""Checks on a model's answer to a fine-tuning example, computed from text alone."""

import re
from typing import Any

from steel_slag_slm.data.paper_qa_pairs import has_standalone_numbers, unbacked_numbers

_SOURCE_LABEL = re.compile(r"\[P(\d+)\]")
# The trained refusal and the usual ways a model says the sources lack the answer
_REFUSAL = re.compile(
    r"(?:do(?:es)? not|don't|doesn't|cannot|can't|unable to) (?:answer|address|contain|cover"
    r"|provide|mention|include|say)|not (?:answered|covered|mentioned|addressed) (?:in|by)"
    r"|no information",
    re.IGNORECASE,
)


def check_answer(example: dict[str, Any], answer: str) -> dict[str, Any]:
    """Return the checks that apply to the example's kind.

    With sources (grounded, refusal): refused (says the sources lack the answer),
    unknown_citations ([P#] labels that are not among the sources), unbacked_numbers
    (numbers absent from the sources). Without sources (general, generalized):
    has_numbers (quotes a value, which the model was trained not to do).
    """
    user = example["messages"][-2]["content"]
    if "<sources>" not in user:
        return {"has_numbers": has_standalone_numbers(answer)}
    sources = user.split("</sources>")[0]
    labels = set(_SOURCE_LABEL.findall(sources))
    return {
        "refused": _REFUSAL.search(answer) is not None,
        "cited": bool(_SOURCE_LABEL.search(answer)),
        "unknown_citations": sorted(set(_SOURCE_LABEL.findall(answer)) - labels),
        "unbacked_numbers": sorted(unbacked_numbers(answer, sources)),
    }
