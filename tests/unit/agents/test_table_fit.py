from collections.abc import Sequence

from steel_slag_slm.agents.table_fit import TableFit, fit_lookup, table_note
from steel_slag_slm.data.slag_catalogue import SlagCatalogueEntry
from steel_slag_slm.rag.slag_lookup import SheetRow, SlagEvidence, lookup_of, render_evidence

DURABILITY = "7 Durability"
ENTRY = SlagCatalogueEntry(
    "W1", "MAT-0001", None, "EAF", {"cao_pct": 38.0}, (), 95.0, True, (), None
)


def _row(method: str) -> SheetRow:
    values = {"Test_Method": method, "Durability_Notes": "x" * 300}
    return SheetRow(DURABILITY, "W1", "MAT-0001", None, None, values, {})


def _steam_first(_: str, rows: Sequence[str]) -> list[int]:
    return sorted(range(len(rows)), key=lambda i: "steam" not in rows[i])


def test_one_slag_with_many_rows_keeps_only_its_best_rows() -> None:
    rows = [_row(f"autoclave {n}") for n in range(30)] + [_row("steam test")]
    lookup = lookup_of([SlagEvidence("S1", ENTRY, None, {DURABILITY: rows})])

    shown = fit_lookup(lookup, "Is the steam test enough?", TableFit(2000, _steam_first))

    text = render_evidence(shown)
    assert len(text) <= 2000
    assert "steam test" in text and text.count("autoclave") < 30
    assert "most relevant of 31 are shown" in (table_note(lookup, shown) or "")


def test_a_table_that_fits_is_left_whole() -> None:
    lookup = lookup_of([SlagEvidence("S1", ENTRY, None, {DURABILITY: [_row("steam test")]})])

    shown = fit_lookup(lookup, "steam?", TableFit(9000, _steam_first))

    assert table_note(lookup, shown) is None
