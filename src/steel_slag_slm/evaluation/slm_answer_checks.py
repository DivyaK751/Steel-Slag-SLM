"""Check an answer against answer_question_slm's rules, from its text and evidence alone.

Used on Gemini's fine-tuning answers (step C), and later on the fine-tuned model's own.
Checks that code can settle: labels, the confidence line, the background paragraph. Whether
each claim matches its source is left to a judge model; numbers missing from the evidence
are listed for it, since a calculation or comparison may rightly produce new ones.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from steel_slag_slm.agents.answer_writer import cited_labels, defined_labels
from steel_slag_slm.data.paper_qa_pairs import has_standalone_numbers, unbacked_numbers

BACKGROUND_START = "General background (not from the sources):"
_LABEL = re.compile(r"\b[SP]\d+\b")
# A bracket that starts with a label: "[S1]", "[S1, P2]", "[S1 EXP-0004 / Mix 20%]"
_LABEL_BRACKET = re.compile(r"\[\s*[SP]\d+\b[^\[\]]*\]")
_CONFIDENCE = re.compile(r"^\**Confidence:?\**\s*(high|medium|low)\s*[-–—:]+\s*(\S.*)$", re.I)
# Where the evidence names each label's paper: "[S1] W123 MAT-0002 ..." and "(W123, text)"
_SLAG_PAPER = re.compile(r"^\[(S\d+)\] (W\d+)\b", re.M)
_PASSAGE_PAPER = re.compile(r"^\[(P\d+)\] .*\((W\d+), \w+\)\s*$", re.M)
_MIN_WORDS = 10
_PASSAGES_HEADING = "\n## Paper passages\n"
_PASSAGE_START = re.compile(r"\n(?=\[P\d+\] )")
_ALWAYS_KEPT = ("# Question", "## Keep in mind")
_ANY_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


@dataclass(frozen=True, slots=True)
class AnswerChecks:
    """What the checks found; problems are the ones that rule an answer out."""

    unknown_labels: list[str] = field(default_factory=list)  # cited, never defined
    unbacked_numbers: list[str] = field(default_factory=list)  # for the judge to verify
    confidence: str | None = None  # high, medium or low; None when the line is missing
    cited_papers: int = 0
    background_has_values: bool = False  # numbers or labels in the background paragraph
    word_count: int = 0

    @property
    def problems(self) -> list[str]:
        """Rule breaks that make the answer unusable as a training target, as "kind: detail"."""
        found = []
        if self.unknown_labels:
            labels = ", ".join(self.unknown_labels)
            found.append(f"unknown_label: cites {labels}, not in the evidence")
        if self.confidence is None:
            found.append('confidence: no "Confidence: <level> - <reason>" line at the end')
        elif self.confidence == "high" and self.cited_papers < 2:
            found.append("confidence: high, but the answer cites fewer than two papers")
        if self.background_has_values:
            found.append("background: the background paragraph holds numbers or labels")
        if self.word_count < _MIN_WORDS:
            found.append("other: the answer is too short to be useful")
        return found


def tidy_answer(answer: str) -> str:
    """Write every label bracket as bare labels ("[S1 EXP-4 / Mix]" -> "[S1]", "[S1, P2]" ->
    "[S1][P2]") and the confidence line with a plain " - ", as the prompt asks."""
    text = _LABEL_BRACKET.sub(lambda m: "".join(f"[{x}]" for x in _LABEL.findall(m[0])), answer)
    lines = text.rstrip().split("\n")
    if match := _CONFIDENCE.match(lines[-1].strip()):
        lines[-1] = f"Confidence: {match[1].lower()} - {match[2].strip()}"
    return "\n".join(lines)


def split_background(answer: str) -> tuple[str, str]:
    """The answer without its general background paragraph, and that paragraph ("" if none)."""
    start = answer.find(BACKGROUND_START)
    if start < 0:
        return answer, ""
    end = answer.find("\n\n", start)
    end = len(answer) if end < 0 else end
    return answer[:start] + answer[end:], answer[start:end]


def label_papers(evidence: str) -> dict[str, str]:
    """The paper ID of each S#/P# label the evidence defines."""
    return dict(_SLAG_PAPER.findall(evidence)) | dict(_PASSAGE_PAPER.findall(evidence))


def _unequal_numbers(answer: str, evidence: str) -> list[str]:
    """Numbers in the answer whose value isn't in the evidence: "0.40" matches "0.4" and "0,4"."""
    values = {float(n.replace(",", ".")) for n in _ANY_NUMBER.findall(evidence)}
    return sorted(n for n in unbacked_numbers(answer, evidence) if float(n) not in values)


def _cited_tables(text: str, wanted: set[str]) -> list[str]:
    """The question, its notes, and the table lines (with their indented details) that name a
    wanted label, under their section headings."""
    sections: list[list[str]] = []
    keeping = False  # whether the last unindented line was kept
    for line in text.split("\n"):
        if line.startswith("#") or not sections:
            sections.append([line])
        elif sections[-1][0].startswith(_ALWAYS_KEPT):
            sections[-1].append(line)
        elif line.startswith("  "):  # Phases, Notes: part of the line above
            if keeping:
                sections[-1].append(line)
            continue
        elif wanted & set(_LABEL.findall(line)):
            sections[-1].append(line)
        keeping = bool(sections[-1]) and sections[-1][-1] == line and not line.startswith("#")
    kept = [lines for lines in sections if lines[0].startswith(_ALWAYS_KEPT) or any(lines[1:])]
    return ["\n".join(section).strip() for section in kept]


def cited_evidence(evidence: str, labels: Iterable[str]) -> str:
    """The evidence cut to what an answer cites: the question and its notes, the cited
    slags' lines and the cited passages, so a judge reads only what it must check."""
    wanted = set(labels)
    tables, _, passages = evidence.partition(_PASSAGES_HEADING)
    parts = _cited_tables(tables, wanted)
    cited = [
        block.strip()
        for block in _PASSAGE_START.split(passages)
        if (label := re.match(r"\[(P\d+)\] ", block.strip())) and label[1] in wanted
    ]
    if cited:
        parts.append("## Paper passages\n\n" + "\n\n".join(cited))
    return "\n\n".join(parts)


def check_answer(answer: str, evidence: str) -> AnswerChecks:
    """Check a tidied answer (tidy_answer) against the evidence it was written from."""
    sourced, background = split_background(answer)
    lines = answer.rstrip().split("\n")
    confidence = _CONFIDENCE.match(lines[-1].strip())
    cited = cited_labels(answer)
    papers = label_papers(evidence)
    defined = defined_labels(evidence)
    return AnswerChecks(
        unknown_labels=[label for label in cited if label not in defined],
        unbacked_numbers=_unequal_numbers(sourced, evidence),
        confidence=confidence[1].lower() if confidence else None,
        cited_papers=len({papers[label] for label in cited if label in papers}),
        background_has_values=bool(background)
        and (has_standalone_numbers(background) or bool(_LABEL_BRACKET.search(background))),
        word_count=len(answer.split()),
    )
