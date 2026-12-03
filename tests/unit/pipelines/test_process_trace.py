from dataclasses import replace

from steel_slag_slm.agents.question_form import ColumnFilter, QuestionForm
from steel_slag_slm.agents.router import RoutePlan, ToolCall, ToolResults
from steel_slag_slm.data.slag_catalogue import SlagCatalogueEntry
from steel_slag_slm.pipelines.prepare_evidence import PreparedEvidence
from steel_slag_slm.pipelines.process_trace import build_trace, describe_filter
from steel_slag_slm.rag.search import SearchHit
from steel_slag_slm.rag.similar_slags import ProfileCheck, SimilarSlag, SimilarSlags, SlagProfile
from steel_slag_slm.rag.slag_lookup import LookupReads, SheetRow, SlagEvidence, lookup_of
from steel_slag_slm.schemas import Chunk

ENTRY = SlagCatalogueEntry("W1", "M1", None, "BOF", {"cao_pct": 40.0}, (), 90.0, True, (), None)
CONCRETE = "6 Concrete Performance"
VALUES = {
    "Water_Binder_Ratio": "0.4",
    "SCM_Replacement_pct": "20",
    "Compressive_Strength_28d_MPa": "41",
}
ROW = SheetRow(CONCRETE, "W1", "M1", None, "MX1", VALUES, {})
PROFILE = SlagProfile(steel_slag_type="BOF", oxides={"cao_pct": 41.0})
FORM = QuestionForm(
    message_type="question",
    values_only=True,
    properties=["concrete_performance.compressive_strength_28d_mpa"],
    filters=[ColumnFilter(column="concrete_performance.scm_replacement_pct", op="=", value=20.0)],
    search_query="28-day strength of concrete with 20% BOF slag",
)


def _prepared(results: ToolResults, evidence: str = "[P1] text") -> PreparedEvidence:
    plan = RoutePlan((ToolCall("lookup"),), False, PROFILE, ())
    return PreparedEvidence(FORM, plan, results, evidence, 1.234, True)


def test_filters_read_as_column_operator_value():
    between = ColumnFilter(column="x.age_days", op="between", value=[7.0, 28.0])
    assert describe_filter(FORM.filters[0]) == "concrete_performance.scm_replacement_pct = 20"
    assert describe_filter(between) == "x.age_days between 7 to 28"


def test_the_trace_shows_the_form_the_tools_in_order_and_the_lookup_counts():
    lookup = lookup_of([SlagEvidence("S1", ENTRY, None, {ROW.sheet: [ROW]})])
    reads = LookupReads(("SELECT * FROM `d.sheet_06`",), True, None, 120, 30, 80)
    results = ToolResults(lookup=replace(lookup, reads=reads))
    results.seconds = {"lookup": 0.5, "paper_search": 2.0}

    trace = build_trace(_prepared(results))

    assert trace.read.filters == ["concrete_performance.scm_replacement_pct = 20"]
    assert trace.read.seconds == 1.23
    assert [step.tool for step in trace.tools] == ["lookup", "paper_search"]
    assert trace.lookup is not None
    assert trace.lookup.queries == ["SELECT * FROM `d.sheet_06`"]
    assert trace.lookup.is_cached
    assert (trace.lookup.rows_read, trace.lookup.rows_considered, trace.lookup.rows_kept) == (
        120,
        80,
        1,
    )
    assert (trace.lookup.slags_kept, trace.lookup.papers_kept) == (1, 1)
    assert trace.search is None  # the papers were not searched
    # The asked-for column comes first, then the filtered one, then the rest
    assert [(c.column, c.role) for c in trace.lookup.columns] == [
        ("Compressive_Strength_28d_MPa", "asked"),
        ("SCM_Replacement_pct", "filter"),
        ("Water_Binder_Ratio", "other"),
    ]


def test_the_trace_carries_the_form_for_the_browser_to_send_back():
    prepared = _prepared(ToolResults())

    trace = build_trace(prepared)

    assert trace.form == prepared.form.model_dump(mode="json")
    assert QuestionForm.model_validate(trace.form) == prepared.form


def test_the_trace_lists_similar_slags_and_marks_passages_cut_from_the_evidence():
    similar = SimilarSlags(
        ProfileCheck({"cao_pct": 41.0}, (), 85.0, ("low coverage",)),
        [SimilarSlag(ENTRY, True, 0, ("C2S",), 0.12345, "same type")],
        None,
    )
    hits = [
        SearchHit(0.9, Chunk("W2", "table", "Results", "Strength " * 50, 0, pages=(6,))),
        SearchHit(0.4, Chunk("W3", "text", "Intro", "Slag is used.", 0)),
    ]
    results = ToolResults(similar=similar, passages=hits, search_query="strength")

    trace = build_trace(_prepared(results, evidence="[P1] only the first passage"))

    assert trace.similar is not None
    assert trace.similar.steel_slag_type == "BOF"
    match = trace.similar.matches[0]
    assert (match.label, match.distance, match.shared_phases) == ("S1", 0.123, ["C2S"])
    assert trace.search is not None
    assert [(p.label, p.is_in_evidence) for p in trace.search.passages] == [
        ("P1", True),
        ("P2", False),
    ]
    assert trace.search.passages[0].preview.endswith("…")
