from collections.abc import Sequence

import pytest

from steel_slag_slm.agents.answer_citations import PaperCitations
from steel_slag_slm.agents.named_studies import missing_study_note, named_authors
from steel_slag_slm.agents.router import ToolResults
from steel_slag_slm.rag.search import SearchHit
from steel_slag_slm.schemas import Chunk, PaperCitation


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What did Okonkwo and Lindqvist (2019) report?", ["Okonkwo", "Lindqvist"]),
        ("What CO2 uptake did Takamura et al. (2017) get?", ["Takamura"]),
        ("In Haraldsen's 2021 study, how much free lime?", ["Haraldsen"]),
        ("According to Vasquez-Moreno et al. (2023), how much?", ["Vasquez-Moreno"]),
        ("What did Adeyemi (2024) find?", ["Adeyemi"]),
        ("In a 2026 leaching study of EAF slag, which metal?", []),
        ("How strong is BOF (2019) slag concrete?", []),  # an acronym is not a name
    ],
)
def test_named_authors_finds_the_surnames_of_a_named_study(
    question: str, expected: list[str]
) -> None:
    assert named_authors(question) == expected


def _results(*paper_ids: str) -> ToolResults:
    hits = [
        SearchHit(
            score=1.0, chunk=Chunk(paper_id=paper_id, kind="text", section="", text="", position=0)
        )
        for paper_id in paper_ids
    ]
    return ToolResults(passages=hits)


def _citations(
    authors_by_paper: dict[str, tuple[str, ...]],
) -> tuple[PaperCitations, list[Sequence[str]]]:
    calls: list[Sequence[str]] = []

    def read(paper_ids: Sequence[str]) -> dict[str, PaperCitation]:
        calls.append(paper_ids)
        return {
            paper_id: PaperCitation(None, authors_by_paper[paper_id], None, None)
            for paper_id in paper_ids
            if paper_id in authors_by_paper
        }

    return read, calls


def test_a_note_when_no_evidence_paper_is_by_the_named_authors() -> None:
    read, _ = _citations({"W1": ("Wang Li", "Chen Yu")})

    note = missing_study_note("What did Takamura et al. (2017) get?", _results("W1"), read)

    assert note is not None and "Takamura" in note


def test_no_note_when_a_named_author_wrote_an_evidence_paper() -> None:
    read, _ = _citations({"W1": ("Kenji Takamura",)})

    assert missing_study_note("What did Takamura et al. (2017) get?", _results("W1"), read) is None


def test_the_registry_is_not_read_when_the_question_names_no_authors() -> None:
    read, calls = _citations({})

    assert missing_study_note("Why does steel slag expand?", _results("W1"), read) is None
    assert calls == []
