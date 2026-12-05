"""Fit the lookup's table rows into a size budget for the answer model, best rows first.

A broad question can match dozens of mixes, and every row is written out in full, so the
tables alone can outgrow a small model's context. Rows matched by the question's filters are
ranked by how many asked-for properties they report, then by whether the paper search found
their paper too, then by how completely their paper filled its rows. Similar slags keep their
similarity order. The lowest-ranked rows are dropped until the rendered tables fit.
"""

from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace

from steel_slag_slm.agents.question_form import FormColumn
from steel_slag_slm.rag.slag_lookup import (
    SheetRow,
    SlagEvidence,
    SlagLookup,
    lookup_of,
    lookup_rows,
    render_evidence,
)


@dataclass(frozen=True, slots=True)
class FittedLookup:
    """The rows that fit, and what was left out."""

    lookup: SlagLookup
    rows_left_out: int
    papers_left_out: int  # papers with at least one row left out


def paper_fill_rates(lookup: SlagLookup, columns: Sequence[FormColumn]) -> dict[str, float]:
    """Each paper's filled cells as a share of the cells its rows could fill."""
    per_sheet = Counter(column.sheet for column in columns)
    filled: Counter[str] = Counter()
    possible: Counter[str] = Counter()
    for row in lookup_rows(lookup):
        filled[row.source_id] += len(row.values)
        possible[row.source_id] += max(per_sheet[row.sheet], len(row.values))
    return {paper: filled[paper] / possible[paper] for paper in possible if possible[paper]}


def rank_rows(
    lookup: SlagLookup,
    properties: Sequence[str],
    columns: Sequence[FormColumn],
    searched_papers: Collection[str],
) -> list[SheetRow]:
    """Every row, best first: asked-for properties, then found by search, then fill rate."""
    by_name = {column.name: column for column in columns}
    wanted = {(by_name[p].sheet, by_name[p].header) for p in properties if p in by_name}
    fill_rates = paper_fill_rates(lookup, columns)

    def rank(row: SheetRow) -> tuple[int, bool, float]:
        wanted_count = sum((row.sheet, header) in wanted for header in row.values)
        return (-wanted_count, row.source_id not in searched_papers, -fill_rates[row.source_id])

    return sorted(lookup_rows(lookup), key=rank)  # stable: ties keep lookup order


def fit_lookup(lookup: SlagLookup, ranked: Sequence[SheetRow], max_chars: int) -> FittedLookup:
    """The longest run of ranked rows, best first, whose rendered text fits in max_chars."""
    if len(render_evidence(lookup)) <= max_chars:
        return FittedLookup(lookup, 0, 0)
    low, high = 0, len(ranked)  # binary search: more rows, longer text
    while low < high:
        middle = (low + high + 1) // 2
        if len(render_evidence(_keep(lookup, ranked[:middle]))) <= max_chars:
            low = middle
        else:
            high = middle - 1
    left_out = ranked[low:]
    return FittedLookup(
        _keep(lookup, ranked[:low]),
        rows_left_out=len(left_out),
        papers_left_out=len({row.source_id for row in left_out}),
    )


def _keep(lookup: SlagLookup, rows: Sequence[SheetRow]) -> SlagLookup:
    """The lookup with only these rows; a slag losing all its rows goes too."""
    kept = {id(row) for row in rows}
    slags: list[SlagEvidence] = []
    for slag in lookup.slags:
        rows_by_sheet = {
            sheet: kept_rows
            for sheet, sheet_rows in slag.rows_by_sheet.items()
            if (kept_rows := [row for row in sheet_rows if id(row) in kept])
        }
        if rows_by_sheet or not slag.rows_by_sheet:  # a slag that never had rows stays
            slags.append(replace(slag, rows_by_sheet=rows_by_sheet))
    return replace(lookup_of(slags), reads=lookup.reads)
