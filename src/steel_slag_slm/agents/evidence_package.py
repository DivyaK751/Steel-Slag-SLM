"""Put the tool results for one message into the text the answer model reads.

Order: what to keep in mind, how well the similar slags match, table values with their
sources, then paper passages. Every item names where it came from, so the answer can cite it.
"""

from collections.abc import Collection, Sequence
from dataclasses import replace

from steel_slag_slm.agents.question_form import QuestionForm
from steel_slag_slm.agents.router import RoutePlan, ToolResults
from steel_slag_slm.rag.similar_slags import SimilarSlags
from steel_slag_slm.rag.slag_lookup import (
    ColumnSummary,
    SlagEvidence,
    SlagLookup,
    lookup_of,
    render_evidence,
)

NO_EVIDENCE = "No evidence was found in the extraction tables or the papers for this question."
_REPLY_ONLY = {
    "chat": "Small talk: reply briefly and offer help with steel slag questions. No evidence.",
    "off_topic": "Off-topic: say you can only help with steel slag research. No evidence.",
}


def _notes(form: QuestionForm, results: ToolResults, similar: SimilarSlags | None) -> list[str]:
    notes = list(results.notes)
    if similar is not None:
        notes += [f"User's slag: {flag}" for flag in similar.profile.flags]
    if form.missing_fields:
        notes.append("Not given in the question: " + ", ".join(form.missing_fields))
    return notes


def _match_quality(similar: SimilarSlags) -> list[str]:
    lines = ["## How well the similar slags match"]
    for number, match in enumerate(similar.matches, start=1):
        distance = "not measurable" if match.distance is None else f"{match.distance:.2f}"
        phases = ", ".join(match.shared_phases) or "none shared or not reported"
        lines.append(
            f"- [S{number}] {match.match_label}; oxide distance {distance} (lower is closer); "
            f"shared phases: {phases}"
        )
    return lines


def _passages(results: ToolResults) -> list[str]:
    lines = ["## Paper passages"]
    for number, hit in enumerate(results.passages, start=1):
        chunk = hit.chunk
        where = ", ".join(
            part for part in (chunk.paper_title or chunk.paper_id, chunk.section) if part
        )
        lines.append(f"[P{number}] {where} ({chunk.paper_id}, {chunk.kind})\n{chunk.text}")
    return lines


def _citing_only(summaries: Sequence[ColumnSummary], labels: set[str]) -> list[ColumnSummary]:
    """The summaries with their sources cut to the slags shown (a source starts with its label)."""
    return [
        replace(summary, sources=tuple(s for s in summary.sources if s.split(" ")[0] in labels))
        for summary in summaries
    ]


def fit_lookup(lookup: SlagLookup, max_chars: int, first_papers: Collection[str]) -> SlagLookup:
    """The table cut to max_chars: summary ranges over every slag, rows for the slags that fit.

    Summaries take at most half of max_chars (the first columns, if not all fit) and cite only
    the slags shown. Rows go to slags from first_papers (the papers the passages come from)
    first, then the rest in order, relabelled from S1; at least one slag is shown.
    """
    ordered = sorted(lookup.slags, key=lambda slag: slag.entry.source_id not in first_papers)
    every = lookup_of(ordered)  # summaries over all slags, labels in the order shown

    def shown(slags: Sequence[SlagEvidence], summaries: Sequence[ColumnSummary]) -> SlagLookup:
        labels = {slag.label for slag in slags}
        return SlagLookup(list(slags), _citing_only(summaries, labels), every.sheets_without_data)

    summaries = every.summaries
    while summaries and len(render_evidence(shown([], summaries))) > max_chars // 2:
        summaries = summaries[:-1]
    kept = every.slags[:1]
    for slag in every.slags[1:]:
        if len(render_evidence(shown([*kept, slag], summaries))) > max_chars:
            break
        kept.append(slag)
    return shown(kept, summaries)


def build_evidence(
    question: str,
    plan: RoutePlan,
    form: QuestionForm,
    results: ToolResults,
    max_chars: int,
    max_table_chars: int | None = None,
) -> str:
    """The evidence text for one message, cut to max_chars by dropping the last passages.

    Table values come before passages and are never cut, since they carry the numbers;
    max_table_chars, if given, keeps a catalogue lookup to the slags that fit in it (a small
    answer model can't read every slag of a broad question, and passages need room too).
    """
    head = [f"# Question\n{question.strip()}"]
    if plan.reply_only:
        return "\n\n".join(head + [_REPLY_ONLY.get(form.message_type, NO_EVIDENCE)])
    similar = results.similar
    lookup = results.lookup
    notes = _notes(form, results, similar)
    if lookup is not None and lookup.slags and similar is None and max_table_chars is not None:
        passage_papers = {hit.chunk.paper_id for hit in results.passages}
        shown = fit_lookup(lookup, max_table_chars, passage_papers)
        if len(shown.slags) < len(lookup.slags):
            ranges = (
                f"the summary ranges cover all {len(lookup.slags)}"
                if len(shown.summaries) == len(lookup.summaries)
                else f"summary ranges over all of them are given for {len(shown.summaries)} "
                f"of {len(lookup.summaries)} columns"
            )
            notes.append(
                f"Table rows are shown for {len(shown.slags)} of the {len(lookup.slags)} "
                f"slags that match the question; {ranges}"
            )
        lookup = shown
    if notes:
        head.append("## Keep in mind\n" + "\n".join(f"- {note}" for note in notes))
    tables: list[str] = []
    if similar is not None and similar.matches:
        tables.append("\n".join(_match_quality(similar)))
    if lookup is not None and lookup.slags:
        text = render_evidence(lookup)
        if similar is None:  # slags chosen by the question's filters, not by similarity
            text = text.replace("## Similar slags", "## Slags matching the question", 1)
        tables.append(text)
    if not tables and not results.passages:
        return "\n\n".join(head + [NO_EVIDENCE])
    sections = head + tables
    passages = _passages(results)
    while len(passages) > 1 and len("\n\n".join([*sections, "\n\n".join(passages)])) > max_chars:
        passages.pop()  # the lowest-ranked passage goes first
    if len(passages) > 1:
        sections.append("\n\n".join(passages))
    return "\n\n".join(sections)
