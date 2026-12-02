"""Read parsed tables as text: their "Table N" label, rows, a compact form and contents lists."""

import re
from collections.abc import Callable

from steel_slag_slm.schemas import TableDescription

# Docling pads every cell to its column's width and adds a |---| line; neither carries content
_SEPARATOR_ROW = re.compile(r"^\s*\|?[\s|:-]+\|?\s*$")
_CELL_BOUNDARY = re.compile(r"(?<!\\)\|")  # "\|" is a pipe inside a cell, not a boundary
_TABLE_LABEL = re.compile(
    r"^\s*(?:table|tabla|tab\.)\s*[-.]?\s*(?P<number>\d+|[ivxl]+)\b", re.IGNORECASE
)
_CONTENTS_LIST = re.compile(r"\.{8,}|\bkazalo vsebine\b|\btable of contents\b", re.IGNORECASE)


def is_table_row(line: str) -> bool:
    """Return True for a line of a Markdown table."""
    return line.lstrip().startswith("|")


def compact_markdown_table(text: str) -> str:
    """Drop cell padding and separator rows from a Markdown table, keeping its caption lines.

    Cell text is kept exactly; only the spaces around it go, which cuts a table's tokens by
    about a fifth, so more of its rows fit in what the reranker reads.
    """
    lines: list[str] = []
    for line in text.splitlines():
        if not is_table_row(line):
            lines.append(line.rstrip())
        elif not _SEPARATOR_ROW.match(line):
            lines.append(f"| {' | '.join(_cells(line))} |")
    return "\n".join(lines).strip()


def table_rows(text: str) -> list[list[str]]:
    """Return the cells of each table row, header first, without separator rows or captions."""
    return [
        _cells(line)
        for line in text.splitlines()
        if is_table_row(line) and not _SEPARATOR_ROW.match(line)
    ]


def _cells(row: str) -> list[str]:
    """Split a row into its cells; the outer pipes are optional in Markdown."""
    parts = _CELL_BOUNDARY.split(row.strip())
    if parts and not parts[0].strip():
        parts = parts[1:]
    if parts and not parts[-1].strip():
        parts = parts[:-1]
    return [part.strip() for part in parts]


def table_caption(text: str) -> str:
    """Return the caption lines a table block starts with, before its first row; "" if none."""
    lines: list[str] = []
    for line in text.splitlines():
        if is_table_row(line):
            break
        if line.strip():
            lines.append(line.strip())
    return "\n".join(lines)


def table_label(text: str) -> str | None:
    """Return "Table N" from the caption a table block starts with, or None without one."""
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    if is_table_row(first_line):
        return None
    match = _TABLE_LABEL.match(first_line)
    return f"Table {match.group('number').upper()}" if match else None


def is_contents_list(text: str) -> bool:
    """Return True for a table of contents: dotted leader lines or a contents heading."""
    return _CONTENTS_LIST.search(text) is not None


def description_lines(
    description: TableDescription | None, fits: Callable[[str], bool] = lambda _: True
) -> list[str]:
    """Return a table description as lines, most useful first, that fit together.

    The summary is always kept; a later line that would no longer fit is left out.
    """
    if description is None:
        return []
    columns = [
        f"{column.label}: {column.meaning}" + (f" [{column.unit}]" if column.unit else "")
        for column in description.columns
        if column.meaning  # a column's label and unit are already in the header row
    ]
    candidates = [
        _labelled("Columns", columns, "; "),
        _labelled("Terms", [f"{term.term}: {term.meaning}" for term in description.terms], "; "),
        _labelled("Conditions", description.conditions, "; "),
        _labelled("Samples", description.samples, ", "),
        _labelled("Also called", description.synonyms, ", "),
    ]
    lines = [description.summary.strip()]
    for line in filter(None, candidates):
        if fits("\n".join([*lines, line])):
            lines.append(line)
    return [line for line in lines if line]


def _labelled(label: str, items: list[str], separator: str) -> str:
    return f"{label}: {separator.join(items)}" if items else ""
