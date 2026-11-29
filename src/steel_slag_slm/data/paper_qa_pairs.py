"""Checks on the Q&A pairs Gemini wrote from papers, shared by the steps that use them."""

import re
from typing import Any

from steel_slag_slm.data.language_filter import foreign_script

NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
# Words that show a pair is about steel slag; "slag" alone also catches blast furnace slag,
# which is kept since papers compare it with steel slag
_STEEL_SLAG = re.compile(r"slag|\b(?:BOF|EAF|LD|AOD|LF|LMF)\b|ladle|converter", re.IGNORECASE)
# A number standing alone, not the digits of a formula like Ca2SiO4, C3S, CO2 or Mg(OH)2
_STANDALONE_NUMBER = re.compile(r"(?<![A-Za-z\d)\]])\d+(?:[.,]\d+)?")


def evidence_was_found(pair: dict[str, Any]) -> bool:
    """Return True if at least one evidence passage was found word for word in the paper."""
    return any(pair.get("evidence_found", []))


def evidence_is_foreign(pair: dict[str, Any]) -> bool:
    """Return True if the evidence is mostly in a non-Latin script (Japanese, Chinese, ...)."""
    return foreign_script(" ".join(pair["evidence"])) is not None


def numbers_are_backed(pair: dict[str, Any]) -> bool:
    """Return True if every number in the answer also appears in the evidence.

    Formula digits (the 3 of SO3) are not numbers, and "0,6" matches "0.6".
    """
    return _numbers(pair["answer"]) <= _numbers(" ".join(pair["evidence"]))


def _numbers(text: str) -> set[str]:
    return {number.replace(",", ".") for number in _STANDALONE_NUMBER.findall(text)}


def is_about_steel_slag(pair: dict[str, Any]) -> bool:
    """Return True if the question or answer mentions slag (not, e.g., only steel fibers)."""
    return _STEEL_SLAG.search(f"{pair['question']} {pair['answer']}") is not None


def needs_generalizing(pair: dict[str, Any]) -> bool:
    """Return True for a real, on-topic pair that can't be trained on as it is.

    These are rewritten as general knowledge, without the study's numbers: a
    paper-specific pair whose answer has numbers the evidence lacks or whose evidence is
    not in English, and a general pair whose answer carries numbers.
    """
    if not evidence_was_found(pair) or not is_about_steel_slag(pair):
        return False
    if pair["scope"] == "general":
        return has_standalone_numbers(pair["answer"])
    return evidence_is_foreign(pair) or not numbers_are_backed(pair)


def has_standalone_numbers(text: str) -> bool:
    """Return True if text holds a number outside a chemical formula, e.g. "42.5 MPa"."""
    return _STANDALONE_NUMBER.search(text) is not None
