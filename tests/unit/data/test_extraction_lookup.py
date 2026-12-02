from typing import Any

import pytest

from steel_slag_slm.data import extraction_lookup
from steel_slag_slm.data.extraction_lookup import SheetCache, sheet_rows_sql

ROWS = {
    "sheet_06": [{"source_id": "W1", "v": 1}, {"source_id": "W2", "v": 2}],
    "sheet_07": [{"source_id": "W2", "v": 3}],
}


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Every read_tables call the cache makes, answered with ROWS."""
    calls: list[Any] = []

    def fake_read_tables(client, dataset_id, tables, source_ids):
        calls.append((dataset_id, tuple(tables), source_ids))
        return {table: ROWS[table] for table in tables}

    monkeypatch.setattr(extraction_lookup, "read_tables", fake_read_tables)
    return calls


def test_the_cache_reads_every_table_once_and_filters_papers_in_memory(reads):
    cache = SheetCache(None, "p.d", ["sheet_06", "sheet_07"])  # type: ignore[arg-type]

    assert cache.rows(["W2"]) == {"sheet_06": [ROWS["sheet_06"][1]], "sheet_07": ROWS["sheet_07"]}
    assert cache.rows(None) == ROWS
    cache.load()
    assert reads == [("p.d", ("sheet_06", "sheet_07"), None)]  # one read, of every paper


def test_the_cache_reports_the_queries_that_fill_it(reads):
    cache = SheetCache(None, "p.d", ["sheet_06"])  # type: ignore[arg-type]
    assert cache.queries == (sheet_rows_sql("p.d", "sheet_06", for_papers=False),)
    assert cache.queries == ("SELECT * FROM `p.d.sheet_06`",)
    assert reads == []  # naming the queries reads nothing
