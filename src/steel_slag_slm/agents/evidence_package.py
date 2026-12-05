"""Put the tool results for one message into the text the answer model reads.

Order: what to keep in mind, how well the similar slags match, table values with their
sources, then paper passages. Every item names where it came from, so the answer can cite it.
Passages and table rows each have a size budget (agents/table_budget.py ranks the rows).
"""

from collections.abc import Sequence

from steel_slag_slm.agents.question_form import FormColumn, QuestionForm
from steel_slag_slm.agents.router import RoutePlan, ToolResults
from steel_slag_slm.agents.table_budget import fit_lookup, rank_rows
from steel_slag_slm.rag.similar_slags import SimilarSlags
from steel_slag_slm.rag.slag_lookup import lookup_rows, render_evidence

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


def _passages_within(results: ToolResults, max_chars: int) -> str:
    """The passages section, lowest-ranked passages dropped until it fits; empty if none fit."""
    passages = _passages(results)  # a heading, then one entry per passage, best first
    while len(passages) > 1 and len("\n\n".join(passages)) > max_chars:
        passages.pop()  # the lowest-ranked passage goes first
    return "\n\n".join(passages) if len(passages) > 1 else ""


def _lookup_text(
    form: QuestionForm,
    results: ToolResults,
    columns: Sequence[FormColumn],
    max_chars: int,
) -> str:
    """The table rows that fit in max_chars, best first, with a note on any left out."""
    lookup = results.lookup
    if lookup is None or not lookup.slags:
        return ""
    by_filters = results.similar is None  # else similar slags, already in similarity order
    if by_filters:
        searched = {hit.chunk.paper_id for hit in results.passages}
        ranked = rank_rows(lookup, form.properties, columns, searched)
    else:
        ranked = lookup_rows(lookup)
    fitted = fit_lookup(lookup, ranked, max_chars)
    text = render_evidence(fitted.lookup)
    if by_filters:
        text = text.replace("## Similar slags", "## Slags matching the question", 1)
    if fitted.rows_left_out:
        text += (
            f"\n\nLeft out to keep the evidence short: {fitted.rows_left_out} more rows from "
            f"{fitted.papers_left_out} papers also matched. The rows above are the best matches, "
            "not every value the tables hold."
        )
    return text


def build_evidence(
    question: str,
    plan: RoutePlan,
    form: QuestionForm,
    results: ToolResults,
    columns: Sequence[FormColumn],
    passages_max_chars: int,
    tables_max_chars: int,
) -> str:
    """The evidence text for one message: table values, then paper passages, each capped.

    Passages get up to passages_max_chars, lowest-ranked dropped first. Tables get
    tables_max_chars plus whatever the passages leave unused, best rows first.
    """
    head = [f"# Question\n{question.strip()}"]
    if plan.reply_only:
        return "\n\n".join(head + [_REPLY_ONLY.get(form.message_type, NO_EVIDENCE)])
    similar = results.similar
    notes = _notes(form, results, similar)
    if notes:
        head.append("## Keep in mind\n" + "\n".join(f"- {note}" for note in notes))
    passages = _passages_within(results, passages_max_chars)
    table_budget = tables_max_chars + passages_max_chars - len(passages)
    tables: list[str] = []
    if similar is not None and similar.matches:
        tables.append("\n".join(_match_quality(similar)))
    lookup_text = _lookup_text(form, results, columns, table_budget)
    if lookup_text:
        tables.append(lookup_text)
    if not tables and not passages:
        return "\n\n".join(head + [NO_EVIDENCE])
    return "\n\n".join(head + tables + ([passages] if passages else []))
