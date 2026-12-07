"""Apply a question's column filters to the lookup tool's rows, whichever sheet they name.

A filter on one sheet narrows every sheet: a row stays only if it, or a row of the filter's
sheet that describes the same test, meets the filter. A slag type filter keeps whole slags,
and so does a filter on an oxide found only in the trace-element list (Cr2O3, V2O5).
"""

from collections.abc import Sequence
from dataclasses import replace

from steel_slag_slm.agents.question_form import ColumnFilter, FormColumn
from steel_slag_slm.data.slag_chemistry import parse_value_range
from steel_slag_slm.rag.slag_lookup import SheetRow, SlagEvidence, SlagLookup, lookup_of

_CHEMISTRY_SHEET = "2 Feedstock Chemistry"
_SLAG_TYPE = "Steel_Slag_Type"
_LINK_IDS = ("experiment_id", "mix_id")  # finer than the material, used where both sheets do


def value_matches(value: str | float | None, condition: ColumnFilter) -> bool:
    """Whether a reported value meets the condition; a missing value never does.

    Numbers compare as ranges, so "32-48" is above 30 and "= 40" holds for "38-42". Text
    compares without case: "=" for the whole value, "contains" for part of it.
    """
    if value is None:
        return False
    text = str(value)
    if condition.op == "contains" or isinstance(condition.value, str):
        wanted = str(condition.value).casefold()
        found = text.casefold()
        return wanted in found if condition.op == "contains" else found == wanted
    reported = parse_value_range(text)
    if reported is None:
        return False
    low, high = reported
    if isinstance(condition.value, list):
        if condition.op != "between" or len(condition.value) != 2:
            return False
        return high >= min(condition.value) and low <= max(condition.value)
    target = condition.value
    if condition.op == ">":
        return high > target
    if condition.op == "<":
        return low < target
    return low <= target <= high  # "=" (and "between" given one number)


def is_slag_level(column: FormColumn) -> bool:
    """Slag type and chemistry describe the slag itself, not one test of it."""
    return column.header == _SLAG_TYPE or column.sheet == _CHEMISTRY_SHEET


def is_linked(row: SheetRow, other: SheetRow, other_sheet_rows: Sequence[SheetRow]) -> bool:
    """Whether a row of another sheet of the same material describes the same test.

    Experiment and mix IDs must agree only where the other sheet uses the row's ID: papers
    often number a slag's chemistry and its tests as different experiments.
    """
    for id_name in _LINK_IDS:
        mine = getattr(row, id_name)
        if (
            mine
            and getattr(other, id_name) != mine
            and any(getattr(r, id_name) == mine for r in other_sheet_rows)
        ):
            return False
    return True


def row_meets(
    row: SheetRow,
    column: FormColumn,
    condition: ColumnFilter,
    rows_by_sheet: dict[str, list[SheetRow]],
) -> bool:
    """Whether a row meets a condition: by its own value when the column is in its sheet,
    otherwise through a linked row of the column's sheet that meets it."""
    if column.sheet == row.sheet:
        return value_matches(row.values.get(column.header), condition)
    others = rows_by_sheet.get(column.sheet, [])
    return any(
        value_matches(other.values.get(column.header), condition) and is_linked(row, other, others)
        for other in others
    )


def _reports_wanted(row: SheetRow, wanted: dict[str, set[str]]) -> bool:
    return not wanted or any(header in row.values for header in wanted.get(row.sheet, set()))


def filter_lookup(
    lookup: SlagLookup,
    filters: Sequence[ColumnFilter],
    properties: Sequence[str],
    columns: Sequence[FormColumn],
    slag_filters: bool = True,
) -> SlagLookup:
    """Keep only the rows that meet every filter and report an asked-for property.

    With no properties, every row that meets the filters stays. slag_filters False ignores
    slag type and chemistry filters (the similar slags were already chosen by them). Slags
    left without rows are dropped, and the summaries are recomputed from what remains.
    """
    by_name = {column.name: column for column in columns}
    conditions = [
        (by_name[c.column], c)
        for c in filters
        if c.column in by_name and (slag_filters or not is_slag_level(by_name[c.column]))
    ]
    type_conditions = [c for column, c in conditions if column.header == _SLAG_TYPE]
    # Cr2O3 and V2O5 sit inside Trace_Elements text: compare the catalogue's parsed wt%
    oxide_conditions = [(column.trace_oxide, c) for column, c in conditions if column.trace_oxide]
    row_conditions = [
        (column, c)
        for column, c in conditions
        if column.header != _SLAG_TYPE and not column.trace_oxide
    ]
    wanted: dict[str, set[str]] = {}
    for name in properties:
        if name in by_name:
            wanted.setdefault(by_name[name].sheet, set()).add(by_name[name].header)
    slags: list[SlagEvidence] = []
    for slag in lookup.slags:
        if not all(value_matches(slag.entry.steel_slag_type, c) for c in type_conditions):
            continue
        if not all(value_matches(slag.entry.oxides.get(o), c) for o, c in oxide_conditions):
            continue
        rows_by_sheet = {
            sheet: kept
            for sheet, rows in slag.rows_by_sheet.items()
            if (
                kept := [
                    row
                    for row in rows
                    if _reports_wanted(row, wanted)
                    and all(row_meets(row, col, c, slag.rows_by_sheet) for col, c in row_conditions)
                ]
            )
        }
        if rows_by_sheet:
            slags.append(replace(slag, rows_by_sheet=rows_by_sheet))
    return lookup_of(slags)
