"""Fixed, parameterised reads of the extraction tables, for a handful of papers or all."""

import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from google.cloud import bigquery

from steel_slag_slm.data.bigquery_store import query_rows
from steel_slag_slm.data.extraction_tables import LITERATURE_TABLE, PROVENANCE_TABLE

_FOR_PAPERS = "WHERE source_id IN UNNEST(@source_ids)"


def sheet_rows_sql(dataset_id: str, table: str, for_papers: bool) -> str:
    """The query read_sheet_rows runs: one table, for the @source_ids papers or all of them."""
    sql = f"SELECT * FROM `{dataset_id}.{table}`"
    return f"{sql} {_FOR_PAPERS}" if for_papers else sql


def read_sheet_rows(
    client: bigquery.Client, dataset_id: str, table: str, source_ids: Sequence[str] | None
) -> list[dict[str, Any]]:
    """Every row of one extraction table that belongs to these papers; None reads them all."""
    sql = sheet_rows_sql(dataset_id, table, for_papers=source_ids is not None)
    if source_ids is None:
        return query_rows(client, sql)
    return query_rows(client, sql, {"source_ids": list(source_ids)})


def read_tables(
    client: bigquery.Client,
    dataset_id: str,
    tables: Sequence[str],
    source_ids: Sequence[str] | None,
) -> dict[str, list[dict[str, Any]]]:
    """read_sheet_rows for several tables at once, by table name."""
    # The reads are independent, so run them together: about the time of the slowest one
    with ThreadPoolExecutor(max_workers=max(len(tables), 1)) as pool:
        reads = {
            table: pool.submit(read_sheet_rows, client, dataset_id, table, source_ids)
            for table in tables
        }
        return {table: read.result() for table, read in reads.items()}


class SheetCache:
    """Every row of some extraction tables, read once and kept in memory.

    The tables change only when an extraction run is promoted, so the chat reads them once
    instead of on every question; restart the chat API to see new rows.
    """

    def __init__(self, client: bigquery.Client, dataset_id: str, tables: Sequence[str]) -> None:
        self._client = client
        self._dataset_id = dataset_id
        self._tables = tuple(tables)
        self._rows: dict[str, list[dict[str, Any]]] | None = None
        self._lock = threading.Lock()  # questions arrive on several threads

    @property
    def queries(self) -> tuple[str, ...]:
        """The queries that fill the cache, one per table."""
        return tuple(sheet_rows_sql(self._dataset_id, t, for_papers=False) for t in self._tables)

    def load(self) -> None:
        """Read every table now, unless that is done already (e.g. at startup)."""
        with self._lock:
            if self._rows is None:
                self._rows = read_tables(self._client, self._dataset_id, self._tables, None)

    def rows(self, source_ids: Sequence[str] | None) -> dict[str, list[dict[str, Any]]]:
        """The rows of these papers in each table, or every row for None."""
        self.load()
        assert self._rows is not None
        if source_ids is None:
            return self._rows
        wanted = set(source_ids)
        return {
            table: [row for row in rows if row.get("source_id") in wanted]
            for table, rows in self._rows.items()
        }


def read_citations(
    client: bigquery.Client, dataset_id: str, source_ids: Sequence[str]
) -> list[dict[str, Any]]:
    """Title, authors, year and DOI of these papers, from the Scientific Literature sheet."""
    sql = (
        "SELECT source_id, title, authors, publication_year, doi_or_url"
        f" FROM `{dataset_id}.{LITERATURE_TABLE}` {_FOR_PAPERS}"
    )
    return query_rows(client, sql, {"source_ids": list(source_ids)})


def read_provenance(
    client: bigquery.Client, dataset_id: str, source_ids: Sequence[str]
) -> list[dict[str, Any]]:
    """Where in each paper every extracted value was found (page, table or figure)."""
    sql = (
        "SELECT source_id, material_id, experiment_id, fact_or_data_element,"
        " page_or_table_or_figure"
        f" FROM `{dataset_id}.{PROVENANCE_TABLE}` {_FOR_PAPERS}"
    )
    return query_rows(client, sql, {"source_ids": list(source_ids)})
