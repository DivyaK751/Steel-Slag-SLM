from steel_slag_slm.agents.question_form import ColumnFilter, QuestionForm, form_columns
from steel_slag_slm.agents.router import (
    RouteTools,
    add_paper_search,
    lookup_properties,
    plan_route,
    run_route,
    slag_to_match,
)
from steel_slag_slm.data.slag_catalogue import SlagCatalogueEntry
from steel_slag_slm.rag.search import SearchHit
from steel_slag_slm.rag.similar_slags import ProfileCheck, SimilarSlag, SimilarSlags, SlagProfile
from steel_slag_slm.rag.slag_lookup import SheetRow, SlagEvidence, SlagLookup
from steel_slag_slm.schemas import Chunk

COLUMNS = form_columns()
STRENGTH = "concrete_performance.compressive_strength_28d_mpa"
CONCRETE = "6 Concrete Performance"
PROFILE = SlagProfile(steel_slag_type="EAF", oxides={"cao_pct": 38.0, "sio2_pct": 16.0})


def _form(**fields) -> QuestionForm:
    return QuestionForm(message_type=fields.pop("message_type", "question"), **fields)


def _plan(form: QuestionForm, stored: SlagProfile | None = PROFILE) -> list[str]:
    return [call.tool for call in plan_route(form, stored, COLUMNS).calls]


def test_chat_and_off_topic_messages_run_no_tools():
    plan = plan_route(_form(message_type="chat"), PROFILE, COLUMNS)
    assert plan.reply_only and plan.calls == ()


def test_a_values_only_question_about_my_slag_finds_similar_slags_then_looks_them_up():
    form = _form(about_my_slag=True, values_only=True)
    assert _plan(form) == ["similar_slags", "lookup", "paper_search"]


def test_a_reasoning_question_about_my_slag_also_searches_the_papers():
    assert _plan(_form(about_my_slag=True)) == ["similar_slags", "lookup", "paper_search"]


def test_a_values_only_question_looks_up_values_and_still_searches_the_papers():
    # The tables can't tell which study a question means, so the papers are always searched
    form = _form(properties=[STRENGTH], values_only=True)
    assert _plan(form, None) == ["lookup", "paper_search"]


def test_a_question_not_marked_values_only_searches_the_papers_too():
    # A wrong guess about values_only adds evidence instead of losing it
    over_40 = ColumnFilter(column=STRENGTH, op=">", value=40.0)
    form = _form(properties=[STRENGTH], filters=[over_40])
    assert _plan(form, None) == ["lookup", "paper_search"]


def test_filters_alone_are_enough_for_a_lookup():
    over_40 = ColumnFilter(column=STRENGTH, op=">", value=40.0)
    assert _plan(_form(filters=[over_40], values_only=True), None) == ["lookup", "paper_search"]


def test_a_reasoning_question_with_no_columns_only_searches_the_papers():
    assert _plan(_form(), None) == ["paper_search"]


BOF = ColumnFilter(column="feedstock_chemistry.steel_slag_type", op="=", value="BOF")


def test_a_why_question_with_only_a_slag_type_filter_skips_the_lookup():
    # Lookup would return every value of every BOF slag
    assert _plan(_form(filters=[BOF]), None) == ["paper_search"]


def test_a_slag_type_filter_with_its_columns_still_looks_values_up():
    form = _form(filters=[BOF], properties=[STRENGTH])
    assert _plan(form, None) == ["lookup", "paper_search"]


def test_a_value_question_with_only_a_slag_type_filter_looks_values_up():
    assert _plan(_form(filters=[BOF], values_only=True), None) == ["lookup", "paper_search"]


def test_paper_search_is_added_once_with_its_notes():
    form = _form(properties=[STRENGTH], values_only=True)
    plan = add_paper_search(plan_route(form, None, COLUMNS), ["why"])
    again = add_paper_search(plan, ["and why not"])
    assert [call.tool for call in again.calls] == ["lookup", "paper_search"]
    assert again.notes == ("why", "and why not")


def test_chat_never_gets_a_paper_search():
    plan = plan_route(_form(message_type="chat"), None, COLUMNS)
    assert add_paper_search(plan, ["x"]) == plan


def test_my_slag_without_a_stored_composition_is_noted_and_searched():
    plan = plan_route(_form(about_my_slag=True), None, COLUMNS)
    assert [call.tool for call in plan.calls] == ["paper_search"]
    assert "no composition" in plan.notes[0]


def test_oxides_typed_in_the_question_override_the_stored_profile():
    form = _form(
        chemistry={"cao_pct": 50.0},
        filters=[ColumnFilter(column="feedstock_chemistry.steel_slag_type", op="=", value="BOF")],
    )
    slag = slag_to_match(form, PROFILE)
    assert slag is not None and (slag.steel_slag_type, slag.oxides) == ("BOF", {"cao_pct": 50.0})


def _entry(source: str) -> SlagCatalogueEntry:
    return SlagCatalogueEntry(source, "MAT-0001", None, "EAF", {}, (), 95.0, True, (), None)


def _lookup_of(entries) -> SlagLookup:
    rows = {CONCRETE: [SheetRow(CONCRETE, "W1", "MAT-0001", None, None,
                                {"Compressive_Strength_28d_MPa": "41.3"}, {})]}  # fmt: skip
    slags = [SlagEvidence(f"S{i}", e, None, rows) for i, e in enumerate(entries, start=1)]
    return SlagLookup(slags, [], [])


class Recorder:
    """Fake tools that record what they were asked."""

    def __init__(self, matches: int = 1) -> None:
        self.asked: list[tuple[str, object]] = []
        self.matches = matches

    def tools(self) -> RouteTools:
        def similar(profile):
            self.asked.append(("similar", profile.steel_slag_type))
            found = [SimilarSlag(_entry("W1"), True, 0, (), 0.4, "close")][: self.matches]
            check = ProfileCheck({}, (), 100.0, ())
            return SimilarSlags(check, found, None if found else "No EAF slag to compare")

        def lookup(entries, narrow):
            # None asks for every slag in the tables; here those are W2's
            self.asked.append(
                ("lookup", None if entries is None else [e.source_id for e in entries])
            )
            return narrow(_lookup_of([_entry("W2")] if entries is None else entries))

        def search(query, top_k):
            self.asked.append(("search", query))
            return [SearchHit(0.9, Chunk("W9", "text", "Results", "Strength rose.", 0))]

        return RouteTools(similar, lookup, search)


def test_running_my_slag_looks_up_exactly_the_similar_slags():
    recorder = Recorder()
    form = _form(about_my_slag=True, properties=[STRENGTH], values_only=True)
    results = run_route(
        "q", plan_route(form, PROFILE, COLUMNS), form, recorder.tools(), COLUMNS, 15
    )
    assert recorder.asked == [("similar", "EAF"), ("lookup", ["W1"]), ("search", "q")]
    assert results.lookup is not None and len(results.lookup.slags) == 1


def test_when_the_tables_have_nothing_the_papers_are_searched_with_the_question():
    recorder = Recorder(matches=0)
    form = _form(about_my_slag=True)
    results = run_route(
        "how reactive?", plan_route(form, PROFILE, COLUMNS), form, recorder.tools(), COLUMNS, 15
    )
    assert recorder.asked[-1] == ("search", "how reactive?")
    assert "No EAF slag to compare" in results.notes
    assert results.passages
    # The fallback search is recorded after the tools that ran first, with its query
    assert list(results.seconds) == ["similar_slags", "lookup", "paper_search"]
    assert results.search_query == "how reactive?"


def test_a_reasoning_question_with_columns_but_no_filters_only_searches_the_papers():
    # Nothing narrows the lookup, so it would read every catalogue slag
    assert _plan(_form(properties=[STRENGTH]), None) == ["paper_search"]


def test_a_values_only_question_with_columns_but_no_filters_still_looks_values_up():
    form = _form(properties=[STRENGTH], values_only=True)
    assert _plan(form, None) == ["lookup", "paper_search"]


def test_a_reasoning_question_about_my_slag_still_looks_up_the_similar_slags():
    form = _form(about_my_slag=True, properties=[STRENGTH])
    assert _plan(form) == ["similar_slags", "lookup", "paper_search"]


def _lookup_from(sources: list[str], header: str = "Compressive_Strength_28d_MPa") -> SlagLookup:
    slags = [
        SlagEvidence(f"S{i}", _entry(source), None,
                     {CONCRETE: [SheetRow(CONCRETE, source, "MAT-0001", None, None,
                                          {header: "41.3"}, {})]})
        for i, source in enumerate(sources, start=1)
    ]  # fmt: skip
    return SlagLookup(slags, [], [])


def _run_values_only(
    found: SlagLookup, properties: list[str] | None = None
) -> tuple[list[str], list[str]]:
    """Run a values-only question whose lookup returns found; give the tools run and notes."""
    recorder = Recorder()
    tools = recorder.tools()
    tools = RouteTools(tools.similar_slags, lambda *_: found, tools.paper_search)
    form = _form(properties=properties or [STRENGTH], values_only=True)
    plan = plan_route(form, None, COLUMNS)
    results = run_route("q", plan, form, tools, COLUMNS, 15, min_lookup_papers=2)
    return [asked[0] for asked in recorder.asked], results.notes


def test_values_from_enough_papers_still_search_the_papers_once_without_notes():
    assert _run_values_only(_lookup_from(["W1", "W2"])) == (["search"], [])


def test_values_from_too_few_papers_search_the_papers_too():
    asked, notes = _run_values_only(_lookup_from(["W1"]))
    assert asked == ["search"]
    assert "only 1 paper(s)" in notes[0]


def test_an_asked_column_with_no_values_searches_the_papers_too():
    slump = "concrete_performance.workability_slump_mm"
    asked, notes = _run_values_only(_lookup_from(["W1", "W2"]), [STRENGTH, slump])
    assert asked == ["search"]
    assert notes == [f"The extraction tables have no values for {slump}; paper passages were added"]


def test_a_bound_on_a_chemistry_value_looks_values_up_even_for_a_reasoning_question():
    # "Which papers report ladle slag with more than 30% Al2O3?": the tables answer it
    bound = ColumnFilter(column="feedstock_chemistry.al2o3_pct", op=">", value=30.0)
    ladle = ColumnFilter(column="feedstock_chemistry.steel_slag_type", op="=", value="Ladle")

    assert _plan(_form(filters=[ladle, bound]), None) == ["lookup", "paper_search"]
    assert _plan(_form(filters=[ladle]), None) == ["paper_search"]  # no bound: papers only


def test_paper_details_asked_for_fall_back_to_the_bounded_chemistry_column():
    # "Which papers report ladle slag with more than 30% Al2O3?" asks for titles, which the
    # lookup's sheets don't hold: keep the Al2O3 rows instead of dropping every row
    al2o3 = "feedstock_chemistry.al2o3_pct"
    bound = ColumnFilter(column=al2o3, op=">", value=30.0)
    form = _form(properties=["scientific_literature.title"], filters=[bound], values_only=True)

    assert lookup_properties(form, COLUMNS) == [al2o3]
    assert lookup_properties(_form(properties=[STRENGTH]), COLUMNS) == [STRENGTH]
