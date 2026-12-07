import pytest

from steel_slag_slm.agents.question_form import ColumnFilter, form_columns
from steel_slag_slm.agents.table_filters import filter_lookup, is_linked, value_matches
from steel_slag_slm.data.slag_catalogue import SlagCatalogueEntry
from steel_slag_slm.rag.slag_lookup import SheetRow, SlagEvidence, SlagLookup

COLUMNS = form_columns()
CONCRETE = "6 Concrete Performance"
STRENGTH = "concrete_performance.compressive_strength_28d_mpa"
REPLACEMENT = "concrete_performance.scm_replacement_pct"
DURABILITY = "7 Durability"
CHEMISTRY = "2 Feedstock Chemistry"
CARBON = "8 Carbon Uptake"
BOF = ColumnFilter(column="concrete_performance.steel_slag_type", op="=", value="BOF")


def _entry(source: str, slag_type: str, cao: float) -> SlagCatalogueEntry:
    return SlagCatalogueEntry(
        source, "MAT-0001", None, slag_type, {"cao_pct": cao}, (), 95.0, True, (), None
    )


def _row(sheet: str, mix: str | None = None, experiment: str | None = None, **values: str):
    return SheetRow(sheet, "W1", "MAT-0001", experiment, mix, dict(values), {})


@pytest.mark.parametrize(
    ("value", "op", "target", "expected"),
    [
        ("45.2", ">", 40.0, True),
        ("32-48", ">", 40.0, True),  # a range meets a bound if any of it does
        ("38-42", "=", 40.0, True),
        ("20.0", "=", 20.0, True),
        ("12", "between", [10.0, 15.0], True),
        ("BOF", "=", "bof", True),
        ("Water cured 28 d", "contains", "cured", True),
        ("not reported", ">", 1.0, False),
        (None, "=", "BOF", False),
    ],
)
def test_values_are_compared_as_ranges_or_case_free_text(value, op, target, expected):
    condition = ColumnFilter(column=STRENGTH, op=op, value=target)
    assert value_matches(value, condition) is expected


def _lookup() -> SlagLookup:
    rows = {
        CONCRETE: [
            _row(CONCRETE, SCM_Replacement_pct="20", Compressive_Strength_28d_MPa="41.3"),
            _row(CONCRETE, SCM_Replacement_pct="40", Compressive_Strength_28d_MPa="30.1"),
            _row(CONCRETE, SCM_Replacement_pct="20", Workability_Slump_mm="80"),
        ],
        "7 Durability": [_row("7 Durability", Expansion_pct="0.4")],
    }
    slag = SlagEvidence("S1", _entry("W1", "BOF", 45.0), None, rows)
    return SlagLookup([slag], [], [])


def test_result_filters_and_properties_keep_only_the_rows_that_answer():
    filters = [ColumnFilter(column=REPLACEMENT, op="=", value=20.0)]

    narrowed = filter_lookup(_lookup(), filters, [STRENGTH], COLUMNS)

    (slag,) = narrowed.slags
    assert list(slag.rows_by_sheet) == [CONCRETE]
    assert [row.values["Compressive_Strength_28d_MPa"] for row in slag.rows_by_sheet[CONCRETE]] == [
        "41.3"
    ]
    assert "7 Durability" in narrowed.sheets_without_data
    (summary,) = [s for s in narrowed.summaries if s.column == "Compressive_Strength_28d_MPa"]
    assert (summary.low, summary.high) == (41.3, 41.3)


def test_slags_with_nothing_left_are_dropped():
    filters = [ColumnFilter(column=REPLACEMENT, op="=", value=60.0)]
    assert filter_lookup(_lookup(), filters, [STRENGTH], COLUMNS).slags == []


def _slag(rows: dict[str, list[SheetRow]], slag_type: str = "BOF") -> SlagLookup:
    return SlagLookup([SlagEvidence("S1", _entry("W1", slag_type, 45.0), None, rows)], [], [])


def _values(lookup: SlagLookup, sheet: str, header: str) -> list[str]:
    return [
        row.values[header] for slag in lookup.slags for row in slag.rows_by_sheet.get(sheet, [])
    ]


def test_a_filter_on_one_sheet_narrows_the_rows_of_the_same_mix_in_another():
    lookup = _slag({
        CONCRETE: [_row(CONCRETE, "M20", SCM_Replacement_pct="20"),
                   _row(CONCRETE, "M40", SCM_Replacement_pct="40")],
        DURABILITY: [_row(DURABILITY, "M20", Expansion_pct="0.2"),
                     _row(DURABILITY, "M40", Expansion_pct="0.6")],
    })  # fmt: skip
    filters = [ColumnFilter(column=REPLACEMENT, op="=", value=20.0)]

    narrowed = filter_lookup(lookup, filters, ["durability.expansion_pct"], COLUMNS)

    assert _values(narrowed, DURABILITY, "Expansion_pct") == ["0.2"]


def test_rows_without_a_shared_id_follow_their_material():
    lookup = _slag({
        CONCRETE: [_row(CONCRETE, "M20", SCM_Replacement_pct="20")],
        CARBON: [_row(CARBON, CO2_Uptake_kg_per_t="55")],
    })  # fmt: skip
    kept = filter_lookup(
        lookup, [ColumnFilter(column=REPLACEMENT, op="=", value=20.0)], [], COLUMNS
    )
    dropped = filter_lookup(
        lookup, [ColumnFilter(column=REPLACEMENT, op="=", value=60.0)], [], COLUMNS
    )

    assert _values(kept, CARBON, "CO2_Uptake_kg_per_t") == ["55"]
    assert dropped.slags == []


def test_a_chemistry_filter_reads_the_chemistry_rows():
    rows = {
        CHEMISTRY: [_row(CHEMISTRY, experiment="EXP-1", CaO_pct="42.5")],
        CONCRETE: [_row(CONCRETE, experiment="EXP-2", Compressive_Strength_28d_MPa="41")],
    }
    over_40 = ColumnFilter(column="feedstock_chemistry.cao_pct", op=">", value=40.0)
    over_50 = ColumnFilter(column="feedstock_chemistry.cao_pct", op=">", value=50.0)

    # The chemistry is numbered EXP-1 and the test EXP-2, so they link through the material
    assert _values(filter_lookup(_slag(rows), [over_40], [STRENGTH], COLUMNS), CONCRETE,
                   "Compressive_Strength_28d_MPa") == ["41"]  # fmt: skip
    assert filter_lookup(_slag(rows), [over_50], [STRENGTH], COLUMNS).slags == []


def test_a_slag_type_filter_keeps_whole_slags_unless_slag_filters_are_off():
    rows = {CONCRETE: [_row(CONCRETE, Compressive_Strength_28d_MPa="41")]}

    assert filter_lookup(_slag(rows, "EAF"), [BOF], [], COLUMNS).slags == []
    assert len(filter_lookup(_slag(rows, "BOF"), [BOF], [], COLUMNS).slags) == 1
    assert len(filter_lookup(_slag(rows, "EAF"), [BOF], [], COLUMNS, slag_filters=False).slags) == 1


def test_ids_count_only_where_the_other_sheet_uses_them():
    mine = _row(DURABILITY, "M20", "EXP-3")
    same_mix = _row(CONCRETE, "M20", "EXP-9")
    other_mix = _row(CONCRETE, "M40", "EXP-9")

    assert is_linked(mine, same_mix, [same_mix, other_mix])
    assert not is_linked(mine, other_mix, [same_mix, other_mix])
    assert is_linked(mine, other_mix, [other_mix])  # the sheet never uses M20


CR2O3 = "feedstock_chemistry.cr2o3_pct"


def test_trace_oxides_are_columns_reported_under_trace_elements():
    by_name = {column.name: column for column in COLUMNS}

    for oxide in ("cr2o3_pct", "v2o5_pct"):
        column = by_name[f"feedstock_chemistry.{oxide}"]
        assert column.trace_oxide == oxide
        assert (column.sheet, column.header, column.unit) == (CHEMISTRY, "Trace_Elements", "%")


def test_a_trace_oxide_bound_keeps_the_slags_whose_catalogue_value_meets_it():
    def slag(label: str, cr2o3: float | None) -> SlagEvidence:
        oxides = {"cao_pct": 45.0} | ({"cr2o3_pct": cr2o3} if cr2o3 is not None else {})
        entry = SlagCatalogueEntry(
            label, "MAT-0001", None, "Stainless Steel", oxides, (), 95.0, True, (), None
        )
        rows = {CHEMISTRY: [_row(CHEMISTRY, Trace_Elements=f"Cr2O3: {cr2o3}%")]}
        return SlagEvidence(label, entry, None, rows)

    lookup = SlagLookup([slag("S1", 9.9), slag("S2", 2.1), slag("S3", None)], [], [])
    condition = ColumnFilter(column=CR2O3, op=">", value=5.0)

    kept = filter_lookup(lookup, [condition], [CR2O3], COLUMNS)

    assert [s.label for s in kept.slags] == ["S1"]
    assert kept.slags[0].rows_by_sheet[CHEMISTRY][0].values["Trace_Elements"] == "Cr2O3: 9.9%"
