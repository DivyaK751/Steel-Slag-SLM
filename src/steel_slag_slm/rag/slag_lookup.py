"""Look up what papers measured on some slags, as cited evidence for the answer model.

The slags are the similar slags, or every slag in the extraction tables; a narrowing step
passed in keeps the rows a question needs before their pages and papers are read.
"""

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

from google.cloud import bigquery

from steel_slag_slm.data.extraction_lookup import (
    SheetCache,
    read_citations,
    read_provenance,
    read_tables,
    sheet_rows_sql,
)
from steel_slag_slm.data.extraction_tables import (
    ID_HEADERS,
    SHEET_TABLES,
    SheetTable,
    column_unit,
    is_filled,
    to_column_name,
)
from steel_slag_slm.data.slag_catalogue import OXIDE_LABELS, SlagCatalogueEntry
from steel_slag_slm.data.slag_chemistry import parse_value_range

# Sheets 03-08: what was done to each slag and how it performed
RESULT_SHEETS = SHEET_TABLES[2:-1]
# Sheets 02-08 are read: chemistry rows are not shown (the catalogue's are), but can filter
LOOKUP_SHEETS = SHEET_TABLES[1:-1]
# Already stated once per slag, so not repeated in every row's values
_NOT_VALUES = (*ID_HEADERS, "Steel_Slag_Type")

ProvenanceKey = tuple[str, str, str | None, str]  # source, material, experiment, column header


@dataclass(frozen=True, slots=True)
class Citation:
    """How to cite one paper."""

    source_id: str
    title: str | None
    authors: str | None
    year: str | None
    doi: str | None


@dataclass(frozen=True, slots=True)
class SheetRow:
    """One row of a workbook sheet, with its column headers, values and where each was found."""

    sheet: str  # workbook tab, e.g. "6 Concrete Performance"
    source_id: str
    material_id: str
    experiment_id: str | None
    mix_id: str | None
    values: dict[str, str]  # workbook column header -> value, filled cells only, sheet order
    locations: dict[str, str]  # column header -> page, table or figure in the paper


@dataclass(frozen=True, slots=True)
class SlagEvidence:
    """Everything the papers report about one similar slag."""

    label: str  # S1, S2, ... in match order; the answer cites slags by it
    entry: SlagCatalogueEntry
    citation: Citation | None
    rows_by_sheet: dict[str, list[SheetRow]]  # workbook tab -> rows; sheets without rows absent


@dataclass(frozen=True, slots=True)
class ColumnSummary:
    """One numeric column of one sheet, across all similar slags."""

    sheet: str
    column: str  # workbook column header, e.g. Compressive_Strength_28d_MPa
    unit: str
    low: float
    high: float
    value_count: int
    study_count: int  # distinct papers
    sources: tuple[str, ...]  # e.g. "S1 p. 6, Table 3"


@dataclass(frozen=True, slots=True)
class LookupReads:
    """What the lookup read from BigQuery before narrowing, so the chat can show its work."""

    queries: tuple[str, ...]  # one per sheet; @source_ids holds the papers when there are any
    is_cached: bool  # True: the rows came from the tables read once at startup, not a new query
    paper_count: int | None  # papers the reads were limited to; None: every paper
    rows_read: int  # rows the queries returned
    slags_considered: int  # slags whose rows were then narrowed by the question's filters
    rows_considered: int  # those slags' rows, before narrowing


@dataclass(frozen=True, slots=True)
class SlagLookup:
    """The lookup tool's answer: per-slag rows, per-column summaries, and sheets with no data."""

    slags: list[SlagEvidence]
    summaries: list[ColumnSummary]
    sheets_without_data: list[str]
    reads: LookupReads | None = None  # set by lookup_slags


def lookup_rows(lookup: SlagLookup) -> list[SheetRow]:
    """Every sheet row of every slag in the lookup."""
    return [row for slag in lookup.slags for rows in slag.rows_by_sheet.values() for row in rows]


def index_locations(provenance: Sequence[Mapping[str, Any]]) -> dict[ProvenanceKey, str]:
    """Where each value was found, keyed by paper, material, experiment and column header."""
    index: dict[ProvenanceKey, list[str]] = {}
    for row in provenance:
        location = row.get("page_or_table_or_figure")
        if not location:
            continue
        key = (
            row["source_id"],
            row["material_id"],
            row.get("experiment_id"),
            row["fact_or_data_element"],
        )
        if location not in index.setdefault(key, []):
            index[key].append(location)
    return {key: "; ".join(locations) for key, locations in index.items()}


def select_slag_rows(
    rows: Sequence[Mapping[str, Any]], entry: SlagCatalogueEntry
) -> list[Mapping[str, Any]]:
    """The rows of one sheet about this slag.

    Rows of the slag's experiment when the sheet has any, otherwise every row of its material:
    papers often number a slag's chemistry and its tests as different experiments.
    """
    material_rows = [
        row
        for row in rows
        if row["source_id"] == entry.source_id and row["material_id"] == entry.material_id
    ]
    same_experiment = [r for r in material_rows if r.get("experiment_id") == entry.experiment_id]
    return same_experiment if entry.experiment_id and same_experiment else material_rows


def to_sheet_row(sheet_table: SheetTable, row: Mapping[str, Any]) -> SheetRow:
    """One table row as a sheet row: workbook headers and filled values, no locations yet."""
    values = {
        header: str(row[to_column_name(header)]).strip()
        for header in sheet_table.headers
        if header not in _NOT_VALUES and is_filled(row.get(to_column_name(header)))
    }
    return SheetRow(
        sheet=sheet_table.sheet,
        source_id=row["source_id"],
        material_id=row["material_id"],
        experiment_id=row.get("experiment_id"),
        mix_id=row.get("mix_id"),
        values=values,
        locations={},
    )


def _with_locations(row: SheetRow, locations: Mapping[ProvenanceKey, str]) -> SheetRow:
    key = (row.source_id, row.material_id, row.experiment_id)
    found = {header: locations.get((*key, header)) for header in row.values}
    return replace(row, locations={header: where for header, where in found.items() if where})


def stand_in_entry(
    source_id: str, material_id: str, steel_slag_type: str | None
) -> SlagCatalogueEntry:
    """A slag with results but no chemistry row, so it is missing from the catalogue."""
    return SlagCatalogueEntry(
        source_id=source_id,
        material_id=material_id,
        experiment_id=None,  # so every row of the material is its own
        steel_slag_type=steel_slag_type,
        oxides={},
        mineral_phases=(),
        oxide_coverage_pct=0.0,
        is_comparable=False,
        flags=(),
        notes=None,
    )


def entries_with_rows(
    catalogue: Sequence[SlagCatalogueEntry],
    rows_by_table: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[SlagCatalogueEntry]:
    """Every catalogue slag, then a stand-in for each material the rows have that it lacks."""
    known = {(entry.source_id, entry.material_id) for entry in catalogue}
    types: dict[tuple[str, str], str | None] = {}
    for sheet_table in LOOKUP_SHEETS:
        for row in rows_by_table.get(sheet_table.table, []):
            key = (row["source_id"], row["material_id"])
            if key not in known and not types.get(key):
                types[key] = row.get("steel_slag_type") or None
    return [*catalogue, *(stand_in_entry(*key, slag_type) for key, slag_type in types.items())]


def _summarise_column(
    sheet: str, header: str, unit: str, slags: Sequence[SlagEvidence]
) -> ColumnSummary | None:
    """Range, value count, study count and sources of one numeric column; None if no values."""
    ranges, studies, sources = [], set(), []
    for slag in slags:
        for row in slag.rows_by_sheet.get(sheet, []):
            parsed = parse_value_range(row.values.get(header, ""))
            if parsed is None:
                continue
            ranges.append(parsed)
            studies.add(row.source_id)
            where = row.locations.get(header)
            source = f"{slag.label} {where}" if where else slag.label
            if source not in sources:
                sources.append(source)
    if not ranges:
        return None
    return ColumnSummary(
        sheet=sheet,
        column=header,
        unit=unit,
        low=min(low for low, _ in ranges),
        high=max(high for _, high in ranges),
        value_count=len(ranges),
        study_count=len(studies),
        sources=tuple(sources),
    )


def summarise_columns(slags: Sequence[SlagEvidence]) -> list[ColumnSummary]:
    """A summary of every numeric column with data, in sheet and column order."""
    summaries = (
        _summarise_column(sheet_table.sheet, header, unit, slags)
        for sheet_table in RESULT_SHEETS
        for header in sheet_table.headers
        if header not in _NOT_VALUES and (unit := column_unit(header)) is not None
    )
    return [summary for summary in summaries if summary is not None]


def add_sources(
    lookup: SlagLookup,
    citations: Sequence[Mapping[str, Any]],
    provenance: Sequence[Mapping[str, Any]],
) -> SlagLookup:
    """Add each slag's paper and each value's page, table or figure, and re-summarise."""
    locations = index_locations(provenance)
    cited = {
        row["source_id"]: Citation(
            source_id=row["source_id"],
            title=row.get("title"),
            authors=row.get("authors"),
            year=row.get("publication_year"),
            doi=row.get("doi_or_url"),
        )
        for row in citations
    }
    slags = [
        replace(
            slag,
            citation=cited.get(slag.entry.source_id),
            rows_by_sheet={
                sheet: [_with_locations(row, locations) for row in rows]
                for sheet, rows in slag.rows_by_sheet.items()
            },
        )
        for slag in lookup.slags
    ]
    return replace(lookup, slags=slags, summaries=summarise_columns(slags))


def build_lookup(
    entries: Sequence[SlagCatalogueEntry],
    rows_by_table: Mapping[str, Sequence[Mapping[str, Any]]],
) -> SlagLookup:
    """Assemble these slags' rows, already read from BigQuery, without their sources yet."""
    # Each sheet's rows grouped by material once, so each slag scans only its own
    by_material: dict[str, dict[tuple[str, str], list[Mapping[str, Any]]]] = {}
    for sheet_table in LOOKUP_SHEETS:
        groups = by_material.setdefault(sheet_table.table, {})
        for row in rows_by_table.get(sheet_table.table, []):
            groups.setdefault((row["source_id"], row["material_id"]), []).append(row)
    seen: set[tuple[Any, ...]] = set()  # two slags of one material would share its rows
    slags = []
    for number, entry in enumerate(entries, start=1):
        rows_by_sheet: dict[str, list[SheetRow]] = {}
        material = (entry.source_id, entry.material_id)
        for sheet_table in LOOKUP_SHEETS:
            own_rows = by_material[sheet_table.table].get(material, [])
            for row in select_slag_rows(own_rows, entry):
                sheet_row = to_sheet_row(sheet_table, row)
                identity = (
                    sheet_table.table,
                    row["source_id"],
                    row["material_id"],
                    row.get("experiment_id"),
                    row.get("mix_id"),
                    tuple(sheet_row.values.items()),
                )
                if sheet_row.values and identity not in seen:
                    seen.add(identity)
                    rows_by_sheet.setdefault(sheet_table.sheet, []).append(sheet_row)
        slags.append(SlagEvidence(f"S{number}", entry, None, rows_by_sheet))
    return lookup_of(slags)


def lookup_of(slags: list[SlagEvidence]) -> SlagLookup:
    """These slags with their column summaries and the result sheets none of them has."""
    with_data = {sheet for slag in slags for sheet in slag.rows_by_sheet}
    missing = [table.sheet for table in RESULT_SHEETS if table.sheet not in with_data]
    return SlagLookup(slags, summarise_columns(slags), missing)


def _read_sources(client: bigquery.Client, dataset_id: str, lookup: SlagLookup) -> SlagLookup:
    source_ids = sorted({slag.entry.source_id for slag in lookup.slags})
    if not source_ids:
        return lookup
    with ThreadPoolExecutor(max_workers=2) as pool:
        citations = pool.submit(read_citations, client, dataset_id, source_ids)
        provenance = pool.submit(read_provenance, client, dataset_id, source_ids)
        return add_sources(lookup, citations.result(), provenance.result())


def lookup_slags(
    client: bigquery.Client,
    dataset_id: str,
    entries: Sequence[SlagCatalogueEntry] | None,
    catalogue: Sequence[SlagCatalogueEntry],
    narrow: Callable[[SlagLookup], SlagLookup],
    cache: SheetCache | None = None,
) -> SlagLookup:
    """Read these slags' rows from project.dataset, narrow them, then add their sources.

    With entries None, every slag in the tables is read: the catalogue's, plus stand-ins for
    materials with results but no chemistry. Sources are read only for the papers left.
    cache, if given, holds the sheets (LOOKUP_SHEETS) already read, so no sheet is queried.
    """
    if entries is not None and not entries:
        return lookup_of([])
    source_ids = None if entries is None else sorted({entry.source_id for entry in entries})
    if cache is not None:
        rows_by_table = cache.rows(source_ids)
        queries = cache.queries
    else:
        tables = [table.table for table in LOOKUP_SHEETS]
        rows_by_table = read_tables(client, dataset_id, tables, source_ids)
        queries = tuple(sheet_rows_sql(dataset_id, t, source_ids is not None) for t in tables)
    chosen = entries_with_rows(catalogue, rows_by_table) if entries is None else entries
    considered = build_lookup(chosen, rows_by_table)
    reads = LookupReads(
        queries=queries,
        is_cached=cache is not None,
        paper_count=None if source_ids is None else len(source_ids),
        rows_read=sum(len(rows) for rows in rows_by_table.values()),
        slags_considered=len(considered.slags),
        rows_considered=len(lookup_rows(considered)),
    )
    return replace(_read_sources(client, dataset_id, narrow(considered)), reads=reads)


def _cite(citation: Citation | None, source_id: str) -> str:
    """One line naming the paper, e.g. "Insights into ... (2023). Authors. DOI"."""
    if citation is None:
        return source_id
    parts = [f"{citation.title or source_id} ({citation.year or 'n.d.'})"]
    parts += [part for part in (citation.authors, citation.doi) if part]
    return ". ".join(parts)


def _format_row(slag: SlagEvidence, row: SheetRow) -> str:
    """One row as "[S1 EXP-0004 / Mix 20%] Header: value; ... (p. 6)"."""
    ids = " / ".join(part for part in (row.experiment_id, row.mix_id) if part)
    cells = "; ".join(f"{header}: {value}" for header, value in row.values.items())
    pages = sorted(set(row.locations.values()))
    where = f" ({'; '.join(pages)})" if pages else ""
    return f"- [{slag.label}{' ' + ids if ids else ''}] {cells}{where}"


def render_evidence(lookup: SlagLookup) -> str:
    """The evidence as text for the answer model: one section per sheet, every item cited."""
    lines = ["## Similar slags"]
    for slag in lookup.slags:
        entry = slag.entry
        lines.append(
            f"[{slag.label}] {entry.source_id} {entry.material_id} ({entry.steel_slag_type}): "
            + _cite(slag.citation, entry.source_id)
        )
    lines += ["", "## Chemistry and mineralogy"]
    for slag in lookup.slags:
        oxides = ", ".join(
            f"{OXIDE_LABELS[column]} {value:g}%" for column, value in slag.entry.oxides.items()
        )
        lines.append(f"- [{slag.label}] {oxides or 'No chemistry reported'}")
        if slag.entry.mineral_phases:
            lines.append(f"  Phases: {', '.join(slag.entry.mineral_phases)}")
        if slag.entry.flags:
            lines.append(f"  Flags: {'; '.join(slag.entry.flags)}")
        if slag.entry.notes:
            lines.append(f"  Notes: {slag.entry.notes}")
    for sheet_table in RESULT_SHEETS:
        lines += ["", f"## {sheet_table.sheet}"]
        if sheet_table.sheet in lookup.sheets_without_data:
            lines.append("No data for these slags.")
            continue
        for summary in (s for s in lookup.summaries if s.sheet == sheet_table.sheet):
            span = f"{summary.low:g}"
            if summary.high != summary.low:
                span += f"-{summary.high:g}"
            lines.append(
                f"Summary {summary.column}: {span} {summary.unit}, {summary.value_count} values, "
                f"{summary.study_count} studies [{'; '.join(summary.sources)}]"
            )
        for slag in lookup.slags:
            lines += [
                _format_row(slag, row) for row in slag.rows_by_sheet.get(sheet_table.sheet, [])
            ]
    return "\n".join(lines)
