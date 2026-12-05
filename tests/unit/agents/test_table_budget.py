from steel_slag_slm.agents.question_form import form_columns
from steel_slag_slm.agents.table_budget import fit_lookup, paper_fill_rates, rank_rows
from steel_slag_slm.data.slag_catalogue import SlagCatalogueEntry
from steel_slag_slm.rag.slag_lookup import SheetRow, SlagEvidence, SlagLookup, render_evidence

CONCRETE = "6 Concrete Performance"
COLUMNS = form_columns()
STRENGTH_7D = "concrete_performance.compressive_strength_7d_mpa"


def _entry(paper: str) -> SlagCatalogueEntry:
    return SlagCatalogueEntry(paper, "MAT-0001", None, "EAF", {}, (), 0.0, False, (), None)


def _row(paper: str, mix: str, values: dict[str, str]) -> SheetRow:
    return SheetRow(CONCRETE, paper, "MAT-0001", "EXP-0001", mix, values, {})


def _lookup(*rows: SheetRow) -> SlagLookup:
    slags = [
        SlagEvidence(f"S{n}", _entry(row.source_id), None, {CONCRETE: [row]})
        for n, row in enumerate(rows, start=1)
    ]
    return SlagLookup(slags, [], [])


def test_rows_reporting_asked_for_properties_rank_first() -> None:
    other = _row("W1", "A", {"Water_Binder_Ratio": "0.4", "Cement_Type": "OPC"})
    wanted = _row("W2", "B", {"Compressive_Strength_7d_MPa": "30"})

    ranked = rank_rows(_lookup(other, wanted), [STRENGTH_7D], COLUMNS, searched_papers=set())

    assert [row.mix_id for row in ranked] == ["B", "A"]


def test_papers_found_by_the_search_break_ties_before_fill_rate() -> None:
    full = _row("W1", "A", {"Compressive_Strength_7d_MPa": "30", "Water_Binder_Ratio": "0.4"})
    searched = _row("W2", "B", {"Compressive_Strength_7d_MPa": "28"})

    ranked = rank_rows(_lookup(full, searched), [STRENGTH_7D], COLUMNS, searched_papers={"W2"})

    assert [row.mix_id for row in ranked] == ["B", "A"]


def test_fill_rate_breaks_the_remaining_ties() -> None:
    sparse = _row("W1", "A", {"Compressive_Strength_7d_MPa": "30"})
    full = _row("W2", "B", {"Compressive_Strength_7d_MPa": "28", "Water_Binder_Ratio": "0.4"})
    lookup = _lookup(sparse, full)

    ranked = rank_rows(lookup, [STRENGTH_7D], COLUMNS, searched_papers=set())

    assert [row.mix_id for row in ranked] == ["B", "A"]
    rates = paper_fill_rates(lookup, COLUMNS)
    assert rates["W2"] > rates["W1"]


def test_a_lookup_that_fits_is_left_whole() -> None:
    lookup = _lookup(_row("W1", "A", {"Compressive_Strength_7d_MPa": "30"}))

    fitted = fit_lookup(lookup, rank_rows(lookup, [], COLUMNS, set()), 100_000)

    assert fitted.lookup is lookup and fitted.rows_left_out == 0


def test_the_lowest_ranked_rows_are_dropped_until_the_text_fits() -> None:
    rows = [_row(f"W{n}", f"M{n}", {"Mix_Proportion_Notes": "x" * 300}) for n in range(10)]
    lookup = _lookup(*rows)
    ranked = rank_rows(lookup, [], COLUMNS, set())

    fitted = fit_lookup(lookup, ranked, 2000)

    text = render_evidence(fitted.lookup)
    assert len(text) <= 2000
    assert "M0" in text and "M9" not in text
    assert fitted.rows_left_out == 10 - len(fitted.lookup.slags)
    assert fitted.papers_left_out == fitted.rows_left_out  # one row per paper here
