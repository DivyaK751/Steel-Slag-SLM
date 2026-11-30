"""Checks on the Q&A pairs Gemini wrote from papers, shared by the steps that use them."""

import re
from typing import Any

from steel_slag_slm.data.language_filter import foreign_script

NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
# Words that show a pair is about steel slag; "slag" alone also catches blast furnace slag,
# which is kept since papers compare it with steel slag
_STEEL_SLAG = re.compile(r"slag|\b(?:BOF|EAF|LD|AOD|LF|LMF)\b|ladle|converter", re.IGNORECASE)
# Standard and method codes ("EN 1744-1", "ASTM D4792", "EPA Method 1311") name a test,
# not a measured value, so their digits are not numbers
_STANDARD_CODE = re.compile(
    r"\b(?:UNE-EN|EN|ASTM|ISO|UNE|AASHTO|JIS|GB/T|GB|BS|DIN|NF|ACI|IS|CEN/TC|Method)"
    r"\s?[A-Z]{0,2}\s?\d[\w./:-]*"
)
# A number standing alone, not the digits of a formula like Ca2SiO4, C3S, CO2 or Mg(OH)2
# nor a coefficient or isotope written before one (2CaO.SiO2, 25Mg)
_STANDALONE_NUMBER = re.compile(r"(?<![A-Za-z\d)\]])\d+(?:[.,]\d+)?(?![\d.,]*[A-Z])")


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
    return not unbacked_numbers(pair["answer"], " ".join(pair["evidence"]))


def unbacked_numbers(answer: str, sources: str) -> set[str]:
    """Return the numbers in answer that sources does not contain ("0,6" matches "0.6")."""
    return _numbers(answer) - _numbers(sources)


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
    """Return True if text holds a number outside a formula or standard code, e.g. "42.5 MPa"."""
    return _STANDALONE_NUMBER.search(_STANDARD_CODE.sub(" ", text)) is not None


# Slag types a rewrite may name only if its original does: (label, pattern)
_SLAG_TYPES = (
    ("BOF", re.compile(r"\b(?:BOFS?|BOS|LD|LDS)\b|basic oxygen|converter", re.IGNORECASE)),
    ("EAF", re.compile(r"\bEAFS?\b|electric arc", re.IGNORECASE)),
    ("ladle", re.compile(r"ladle|\b(?:LFS?|LMFS?)\b", re.IGNORECASE)),
    ("AOD", re.compile(r"\bAODS?\b|argon oxygen", re.IGNORECASE)),
    ("blast furnace", re.compile(r"blast furnace|\b(?:GG?BFS|GGBS|GBF|BFS)\b", re.IGNORECASE)),
    ("induction", re.compile(r"induction furnace|\bIFS\b", re.IGNORECASE)),
)
# Words that state a one-study finding as a rule, unless the original already used them
_RULE_WORDS = re.compile(r"\b(typically|generally|usually|always|invariably)\b", re.IGNORECASE)
_ELEMENTS = set(
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Ti V Cr Mn Fe Co Ni Cu Zn As Se Br "
    "Sr Zr Mo Ag Cd Sn Sb Ba La Ce Nd Sm Eu Gd Dy Y Nb Ga Ge In Rb Cs Li W Pt Au Hg Pb Bi"
    " U Th".split()
)
_CODE_LIKE = re.compile(r"\b[A-Z][A-Za-z]*\d+[A-Za-z\d]*\b")
_ELEMENT_TOKENS = re.compile(r"[A-Z][a-z]?|\d+")
_CEMENT_NOTATION = re.compile(r"C\d*(?:[ASFMH]\d*)*")


def _slag_types(text: str) -> set[str]:
    return {label for label, pattern in _SLAG_TYPES if pattern.search(text)}


def _sample_labels(text: str) -> list[str]:
    """Tokens like "EAFS1", "M2" or "A3": letters and digits that are not a formula."""
    return [token for token in _CODE_LIKE.findall(text) if not _is_formula(token)]


def _is_formula(token: str) -> bool:
    if _CEMENT_NOTATION.fullmatch(token):  # C2S, C3A, C4AF, C12A7, C7MS4
        return True
    parts = _ELEMENT_TOKENS.findall(token)
    return "".join(parts) == token and all(p.isdigit() or p in _ELEMENTS for p in parts)


def rewrite_problems(original: dict[str, Any], question: str, answer: str) -> list[str]:
    """Name the slips in a general rewrite of a pair, compared with the original.

    "number": it still holds a number; "widened": it names a slag type the original does
    not, or drops the slag type the original names (an EAF finding stated for all steel
    slag); "rule": it uses "typically", "always"... where the original did not; "label":
    it holds a sample label such as "EAFS1".
    """
    rewrite = f"{question} {answer}"
    stated = f"{original['question']} {original['answer']}"
    source = " ".join([stated, *original["evidence"]])
    problems = []
    if has_standalone_numbers(rewrite):
        problems.append("number")
    rewrite_types = _slag_types(rewrite)
    if not rewrite_types <= _slag_types(source) or (_slag_types(stated) and not rewrite_types):
        problems.append("widened")
    added_rule_words = {w.lower() for w in _RULE_WORDS.findall(answer)} - {
        w.lower() for w in _RULE_WORDS.findall(original["answer"])
    }
    if added_rule_words:
        problems.append("rule")
    if _sample_labels(rewrite):
        problems.append("label")
    return problems
