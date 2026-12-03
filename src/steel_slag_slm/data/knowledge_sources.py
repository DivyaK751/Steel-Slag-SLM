"""Describe the tables and papers the assistant searches, for the knowledge sources page."""

import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any

from google.cloud import bigquery

from steel_slag_slm.data.bigquery_store import query_rows
from steel_slag_slm.data.extraction_tables import SheetTable
from steel_slag_slm.schemas import (
    PreviewCell,
    SourceColumn,
    SourcePaper,
    SourcePaperPage,
    SourceRowPage,
    SourceTable,
)

logger = logging.getLogger(__name__)

# A search that is just a year, e.g. "2025"
_YEAR_QUERY = re.compile(r"^\d{4}$")


def to_preview_cell(value: Any) -> PreviewCell:
    """Keep numbers, booleans and None as they are; show anything else (dates, lists) as text."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    return str(value)


def describe_table(
    client: bigquery.Client, dataset_id: str, sheet_table: SheetTable
) -> SourceTable:
    """Read one table's size and columns from its metadata."""
    table = client.get_table(f"{dataset_id}.{sheet_table.table}")
    columns = [
        SourceColumn(name=field.name, type=field.field_type, description=field.description)
        for field in table.schema
    ]
    return SourceTable(
        name=sheet_table.table,
        table_id=f"{table.project}.{table.dataset_id}.{table.table_id}",
        sheet=sheet_table.sheet,
        description=table.description,
        row_count=table.num_rows or 0,
        modified=table.modified,
        columns=columns,
    )


def describe_tables(
    client: bigquery.Client, dataset_id: str, sheet_tables: Sequence[SheetTable]
) -> list[SourceTable]:
    """Describe each table in project.dataset, in workbook order."""
    return [describe_table(client, dataset_id, sheet) for sheet in sheet_tables]


def read_table_rows(
    client: bigquery.Client, table_id: str, offset: int, limit: int
) -> SourceRowPage:
    """Read limit rows from offset in the table's stored order (no query is billed)."""
    rows = client.list_rows(table_id, start_index=offset, max_results=limit)
    cells = [[to_preview_cell(value) for value in row.values()] for row in rows]
    return SourceRowPage(rows=cells, total=rows.total_rows or 0, offset=offset)


def to_source_paper(paper_id: str, passages: int, row: Mapping[str, Any] | None) -> SourcePaper:
    """Combine a paper's registry row (None if it has none) with its passage count."""
    row = row or {}
    return SourcePaper(
        paper_id=paper_id,
        title=row.get("title"),
        authors=list(row.get("authors") or []),
        keywords=list(row.get("keywords") or []),
        year=row.get("year"),
        doi=row.get("doi"),
        abstract=row.get("abstract"),
        drive_link=row.get("drive_link"),
        added_at=row.get("added_at"),
        passages=passages,
    )


def read_source_papers(
    client: bigquery.Client, papers_table: str, passages_by_paper: Mapping[str, int]
) -> list[SourcePaper]:
    """Every indexed paper with its registry details, newest first, then by title."""
    rows = query_rows(
        client,
        f"SELECT openalex_id, title, authors, keywords, year, doi, abstract, drive_link, added_at "
        f"FROM `{papers_table}` WHERE openalex_id IN UNNEST(@ids)",
        {"ids": sorted(passages_by_paper)},
    )
    by_id = {row["openalex_id"]: row for row in rows}
    missing = len(passages_by_paper) - len(by_id)
    if missing:
        logger.warning("%d indexed papers have no row in %s", missing, papers_table)
    papers = [
        to_source_paper(paper_id, passages, by_id.get(paper_id))
        for paper_id, passages in passages_by_paper.items()
    ]
    return sorted(papers, key=lambda paper: (-(paper.year or 0), paper.title or paper.paper_id))


def matches_paper(paper: SourcePaper, query: str) -> bool:
    """Whether the query appears, ignoring case, in the title, id, DOI, an author or a keyword.

    A year matches the paper's year only: as text it would also match IDs and DOIs that
    happen to contain it (W2062025113, 10.3989/mc.2025.395224).
    """
    needle = query.strip().lower()
    if _YEAR_QUERY.match(needle):
        return paper.year == int(needle)
    fields = (paper.title, paper.paper_id, paper.doi, *paper.authors, *paper.keywords)
    return any(needle in field.lower() for field in fields if field)


def page_papers(
    papers: Sequence[SourcePaper], query: str, offset: int, limit: int
) -> SourcePaperPage:
    """The papers matching the query (all of them when it is blank), limit at a time."""
    found = [paper for paper in papers if matches_paper(paper, query)] if query.strip() else papers
    page = list(found[offset : offset + limit])
    return SourcePaperPage(papers=page, total=len(found), offset=offset)
