from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

from google.cloud import bigquery

from steel_slag_slm.data import knowledge_sources
from steel_slag_slm.data.extraction_tables import SheetTable
from steel_slag_slm.data.knowledge_sources import (
    describe_tables,
    page_papers,
    read_source_papers,
    read_table_rows,
    to_preview_cell,
)
from steel_slag_slm.schemas import SourcePaper

SHEET = SheetTable("2 Feedstock Chemistry", "sheet_02_feedstock_chemistry", ("CaO_pct",))
MODIFIED = datetime(2026, 11, 30, tzinfo=UTC)


class FakeRows(list):
    """What list_rows returns: the page's rows, plus how many the whole table holds."""

    total_rows = 31


class FakeClient:
    """Answers get_table and list_rows like BigQuery, from one fixed table."""

    def __init__(self) -> None:
        self.listed: tuple[str, int, int] | None = None

    def get_table(self, table_id: str) -> Any:
        project, dataset, table = table_id.split(".")
        schema = [
            bigquery.SchemaField("source_id", "STRING", description="OpenAlex ID"),
            bigquery.SchemaField("cao_pct", "FLOAT64"),
        ]
        return SimpleNamespace(
            project=project,
            dataset_id=dataset,
            table_id=table,
            description="Rows of the sheet",
            num_rows=31,
            modified=MODIFIED,
            schema=schema,
        )

    def list_rows(self, table_id: str, start_index: int, max_results: int) -> FakeRows:
        self.listed = (table_id, start_index, max_results)
        return FakeRows(
            [{"source_id": "W1", "cao_pct": 41.2}, {"source_id": "W2", "cao_pct": None}]
        )


def test_to_preview_cell_keeps_numbers_and_shows_dates_as_text():
    assert to_preview_cell(3) == 3
    assert to_preview_cell(None) is None
    assert to_preview_cell(MODIFIED) == str(MODIFIED)


def test_describe_tables_reads_size_and_described_columns():
    [table] = describe_tables(FakeClient(), "proj.extraction", [SHEET])  # type: ignore[arg-type]
    assert table.name == "sheet_02_feedstock_chemistry"
    assert table.table_id == "proj.extraction.sheet_02_feedstock_chemistry"
    assert table.sheet == "2 Feedstock Chemistry"
    assert (table.row_count, table.modified) == (31, MODIFIED)
    assert [(column.name, column.type, column.description) for column in table.columns] == [
        ("source_id", "STRING", "OpenAlex ID"),
        ("cao_pct", "FLOAT64", None),
    ]


def test_read_table_rows_reads_one_page_and_the_table_total():
    client = FakeClient()
    page = read_table_rows(client, "p.d.t", offset=10, limit=10)  # type: ignore[arg-type]
    assert (page.rows, page.total, page.offset) == ([["W1", 41.2], ["W2", None]], 31, 10)
    assert client.listed == ("p.d.t", 10, 10)


def test_read_source_papers_joins_registry_rows_newest_first(monkeypatch):
    registry = [
        {
            "openalex_id": "W1",
            "title": "Old",
            "authors": ["A"],
            "year": 2005,
            "doi": None,
            "abstract": None,
            "drive_link": None,
            "added_at": None,
        },
        {
            "openalex_id": "W2",
            "title": "New",
            "authors": None,
            "keywords": ["Steel slag", "Carbonation"],
            "year": 2020,
            "doi": "10.1/x",
            "abstract": "Text",
            "drive_link": "https://drive",
            "added_at": MODIFIED,
        },
    ]
    monkeypatch.setattr(knowledge_sources, "query_rows", lambda client, sql, params: registry)
    papers = read_source_papers(None, "p.d.papers", {"W1": 3, "W2": 5, "W3": 1})  # type: ignore[arg-type]
    assert [(paper.paper_id, paper.passages) for paper in papers] == [
        ("W2", 5),
        ("W1", 3),
        ("W3", 1),  # indexed but not registered: listed without details
    ]
    assert papers[0].authors == []
    assert papers[0].keywords == ["Steel slag", "Carbonation"]
    assert papers[1].keywords == []  # NULL in the registry
    assert papers[2].title is None


def paper(paper_id: str, title: str | None, authors: list[str]) -> SourcePaper:
    return SourcePaper(
        paper_id=paper_id,
        title=title,
        authors=authors,
        keywords=["steel slag"] if paper_id == "W2" else [],
        year=None,
        doi=None,
        abstract=None,
        drive_link=None,
        added_at=None,
        passages=1,
    )


PAPERS = [
    paper("W1", "Slag carbonation", ["Huijgen"]),
    paper("W2", "Slag in concrete", ["Yildirim"]),
    paper("W3", None, []),
]


def test_page_papers_slices_every_paper_when_the_query_is_blank():
    page = page_papers(PAPERS, " ", offset=1, limit=1)
    assert ([p.paper_id for p in page.papers], page.total, page.offset) == (["W2"], 3, 1)


def test_page_papers_searches_titles_authors_and_ids_ignoring_case():
    assert [p.paper_id for p in page_papers(PAPERS, "CARBON", 0, 10).papers] == ["W1"]
    assert [p.paper_id for p in page_papers(PAPERS, "yildirim", 0, 10).papers] == ["W2"]
    assert page_papers(PAPERS, "w3", 0, 10).total == 1
    assert [p.paper_id for p in page_papers(PAPERS, "steel", 0, 10).papers] == ["W2"]


def test_page_papers_past_the_end_is_empty_but_keeps_the_total():
    page = page_papers(PAPERS, "", offset=10, limit=5)
    assert (page.papers, page.total) == ([], 3)


def test_page_papers_matches_a_year_by_the_paper_year_only():
    papers = [
        paper("W1", "Old", []).model_copy(update={"year": 2025}),
        # Contains "2025" in its id and DOI, but was published in 2026
        paper("W2025113", "New", []).model_copy(update={"year": 2026, "doi": "10.3989/mc.2025.3"}),
    ]
    assert [p.paper_id for p in page_papers(papers, " 2025 ", 0, 10).papers] == ["W1"]
