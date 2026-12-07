"""Check that a study the question names by its authors is in the evidence.

A small answer model tends to pin evidence from other papers on a named study it cannot find.
A plain note under "Keep in mind" saying no source is by those authors stops that better than
a general rule in the answer prompt.
"""

import re

from steel_slag_slm.agents.answer_citations import PaperCitations
from steel_slag_slm.agents.router import ToolResults

# A surname: a capital then lower case, so acronyms like BOF never match
_NAME = r"[A-Z][a-z][\w-]*"
_YEAR = r"\((?:19|20)\d{2}\)"
_NAMED_STUDY = re.compile(
    rf"\b({_NAME})(?: and ({_NAME}))?(?: et al\.?)? ?{_YEAR}"  # Okonkwo and Lindqvist (2019)
    rf"|\b({_NAME}) et al\b"  # Takamura et al.
    rf"|\b({_NAME})'s (?:19|20)\d{{2}}\b"  # Haraldsen's 2021 study
)


def named_authors(question: str) -> list[str]:
    """The surnames the question names as a study's authors, in order, without repeats."""
    names = [name for match in _NAMED_STUDY.finditer(question) for name in match.groups() if name]
    return list(dict.fromkeys(names))


def _evidence_authors(results: ToolResults, paper_citations: PaperCitations) -> list[str]:
    """The authors of every paper behind the table rows and passages, from the registry."""
    authors = [
        slag.citation.authors
        for slag in (results.lookup.slags if results.lookup else [])
        if slag.citation and slag.citation.authors
    ]
    passage_papers = sorted({hit.chunk.paper_id for hit in results.passages})
    for citation in paper_citations(passage_papers).values():
        authors += citation.authors
    return authors


def missing_study_note(
    question: str, results: ToolResults, paper_citations: PaperCitations
) -> str | None:
    """A note for the answer model when the question names authors who wrote no evidence paper.

    None when the question names no authors (the registry is then not read) or one of them
    wrote a paper behind the table rows or passages.
    """
    names = named_authors(question)
    if not names:
        return None
    known = " ".join(_evidence_authors(results, paper_citations)).lower()
    if any(name.lower() in known for name in names):
        return None
    # A bare fact: the answer model copies notes word for word, and rule 9 of the answer
    # prompt already says to decline
    return f"No paper in the evidence is by {' and '.join(names)}"
