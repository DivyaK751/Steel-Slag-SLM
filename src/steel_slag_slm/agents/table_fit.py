"""Cut a catalogue table to the rows that best answer the question, for a small answer model.

A broad question can match hundreds of slags. The fine-tuned model reads only the rows the
reranker ranks highest, within a character budget, while the summary ranges still cover
every matching slag.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from steel_slag_slm.rag.slag_lookup import (
    ColumnSummary,
    SlagLookup,
    format_row,
    lookup_of,
    render_evidence,
)

RowKey = tuple[int, str, int]  # slag index, sheet, row index within the sheet
_MAX_MISSES = 30  # rows in a row that don't fit: the table is full


@dataclass(frozen=True, slots=True)
class TableFit:
    """How to cut a table: its character budget and how to rank rows for a question."""

    max_chars: int
    rank: Callable[[str, Sequence[str]], Sequence[int]]  # question, row texts -> best first


def _citing_only(summaries: Sequence[ColumnSummary], labels: set[str]) -> list[ColumnSummary]:
    """The summaries with their sources cut to the slags shown (a source starts with its label)."""
    return [
        replace(summary, sources=tuple(s for s in summary.sources if s.split(" ")[0] in labels))
        for summary in summaries
    ]


def _shown(
    every: SlagLookup, kept: dict[int, dict[str, set[int]]], summaries: Sequence[ColumnSummary]
) -> SlagLookup:
    slags = [
        replace(
            every.slags[index],
            rows_by_sheet={
                sheet: [row for i, row in enumerate(rows) if i in kept[index].get(sheet, ())]
                for sheet, rows in every.slags[index].rows_by_sheet.items()
                if kept[index].get(sheet)
            },
        )
        for index in sorted(kept)
    ]
    labels = {slag.label for slag in slags}
    return SlagLookup(slags, _citing_only(summaries, labels), every.sheets_without_data)


def fit_lookup(lookup: SlagLookup, question: str, fit: TableFit) -> SlagLookup:
    """The table cut to fit.max_chars: summary ranges over every slag, then the best rows.

    Slags are relabelled S1, S2, ... by their best row. Summaries take at most half the
    budget (the first columns, if not all fit) and cite only the slags shown; rows are added
    best first while they fit, each with its slag's chemistry.
    """
    keys: list[RowKey] = [
        (index, sheet, i)
        for index, slag in enumerate(lookup.slags)
        for sheet, rows in slag.rows_by_sheet.items()
        for i in range(len(rows))
    ]
    texts = [format_row(lookup.slags[s], lookup.slags[s].rows_by_sheet[sheet][i])
             for s, sheet, i in keys]  # fmt: skip
    ranked = [keys[i] for i in fit.rank(question, texts)]
    slag_order = list(dict.fromkeys(index for index, _, _ in ranked))
    every = lookup_of([lookup.slags[index] for index in slag_order])
    position = {index: n for n, index in enumerate(slag_order)}  # old index -> new
    summaries = every.summaries
    while summaries and len(render_evidence(_shown(every, {}, summaries))) > fit.max_chars // 2:
        summaries = summaries[:-1]
    kept: dict[int, dict[str, set[int]]] = {}
    shown, misses = 0, 0
    for index, sheet, i in ranked:
        rows = kept.setdefault(position[index], {}).setdefault(sheet, set())
        rows.add(i)
        if shown == 0 or len(render_evidence(_shown(every, kept, summaries))) <= fit.max_chars:
            shown, misses = shown + 1, 0
            continue
        rows.discard(i)  # too long: a shorter, lower-ranked row may still fit
        if not rows:
            del kept[position[index]][sheet]
        if not kept[position[index]]:
            del kept[position[index]]
        misses += 1
        if misses == _MAX_MISSES:
            break
    return _shown(every, kept, summaries)


def table_note(full: SlagLookup, shown: SlagLookup) -> str | None:
    """What the cut left out, for the evidence's notes; None if nothing was."""
    total = sum(len(rows) for slag in full.slags for rows in slag.rows_by_sheet.values())
    kept = sum(len(rows) for slag in shown.slags for rows in slag.rows_by_sheet.values())
    if kept == total:
        return None
    ranges = (
        f"the summary ranges cover all {len(full.slags)} slags"
        if len(shown.summaries) == len(full.summaries)
        else f"summary ranges over all {len(full.slags)} slags are given for "
        f"{len(shown.summaries)} of {len(full.summaries)} columns"
    )
    return (
        f"Table rows: the {kept} most relevant of {total} are shown, from {len(shown.slags)} "
        f"of the {len(full.slags)} slags that match the question; {ranges}"
    )
