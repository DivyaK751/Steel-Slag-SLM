from steel_slag_slm.agents.evidence_package import NO_EVIDENCE, build_evidence
from steel_slag_slm.agents.question_form import QuestionForm, form_columns
from steel_slag_slm.agents.router import RoutePlan, ToolCall, ToolResults
from steel_slag_slm.data.slag_catalogue import SlagCatalogueEntry
from steel_slag_slm.rag.search import SearchHit
from steel_slag_slm.rag.similar_slags import ProfileCheck, SimilarSlag, SimilarSlags
from steel_slag_slm.rag.slag_lookup import SheetRow, SlagEvidence, SlagLookup
from steel_slag_slm.schemas import Chunk

CONCRETE = "6 Concrete Performance"
COLUMNS = form_columns()
FORM = QuestionForm(message_type="question", missing_fields=["replacement level"])
PLAN = RoutePlan((ToolCall("lookup"), ToolCall("paper_search")), False, None, ())
ENTRY = SlagCatalogueEntry(
    "W1", "MAT-0001", None, "EAF", {"cao_pct": 38.0}, (), 95.0, True, (), None
)


def _lookup() -> SlagLookup:
    strength = "Compressive_Strength_28d_MPa"
    row = SheetRow(
        CONCRETE, "W1", "MAT-0001", None, None, {strength: "41.3"}, {strength: "Table 4"}
    )
    return SlagLookup([SlagEvidence("S1", ENTRY, None, {CONCRETE: [row]})], [], [])


def _hit(n: int, text: str) -> SearchHit:
    return SearchHit(1.0 / n, Chunk(f"W{n}", "text", "Results", text, 0, paper_title=f"Paper {n}"))


def test_chat_gets_a_reply_instruction_and_no_evidence():
    plan = RoutePlan((), True, None, ())
    chat = QuestionForm(message_type="chat")
    text = build_evidence("thanks!", plan, chat, ToolResults(), COLUMNS, 9000, 9000)
    assert "Small talk" in text and "##" not in text


def test_table_values_come_before_passages_and_every_item_has_its_source():
    results = ToolResults(lookup=_lookup(), passages=[_hit(1, "Strength rose with slag.")])

    text = build_evidence("28-day strength?", PLAN, FORM, results, COLUMNS, 9000, 9000)

    assert text.index("Compressive_Strength_28d_MPa: 41.3") < text.index("[P1] Paper 1")
    assert "Table 4" in text
    assert "## Slags matching the question" in text  # chosen by filters, not similarity
    assert "Not given in the question: replacement level" in text


def test_similar_slags_say_how_close_they_are():
    match = SimilarSlag(ENTRY, True, 0, ("Wüstite",), 0.59, "same type, close chemistry")
    similar = SimilarSlags(ProfileCheck({}, (), 100.0, ("Cr2O3 above 0.5%",)), [match], None)
    results = ToolResults(similar=similar, lookup=_lookup())

    text = build_evidence("my slag?", PLAN, FORM, results, COLUMNS, 9000, 9000)

    assert "[S1] same type, close chemistry; oxide distance 0.59" in text
    assert "User's slag: Cr2O3 above 0.5%" in text
    assert "## Similar slags" in text


def test_the_lowest_ranked_passages_are_dropped_to_fit():
    passages = [_hit(n, "x" * 400) for n in range(1, 6)]
    text = build_evidence("q", PLAN, FORM, ToolResults(passages=passages), COLUMNS, 1200, 9000)
    assert "[P1]" in text and "[P5]" not in text


def test_nothing_found_is_said_plainly():
    assert NO_EVIDENCE in build_evidence("q", PLAN, FORM, ToolResults(), COLUMNS, 9000, 9000)


def _many_rows_lookup(count: int) -> SlagLookup:
    rows = [
        SheetRow(CONCRETE, "W1", "MAT-0001", f"EXP-{n:04d}", None, {"Notes": "y" * 200}, {})
        for n in range(count)
    ]
    return SlagLookup([SlagEvidence("S1", ENTRY, None, {CONCRETE: rows})], [], [])


def test_table_rows_beyond_their_budget_are_left_out_with_a_note() -> None:
    results = ToolResults(lookup=_many_rows_lookup(40))

    text = build_evidence("q", PLAN, FORM, results, COLUMNS, 1, 3000)

    assert "EXP-0000" in text and "EXP-0039" not in text
    assert "more rows from 1 papers also matched" in text


def test_tables_get_the_space_the_passages_leave_unused() -> None:
    results = ToolResults(lookup=_many_rows_lookup(40))

    tight = build_evidence("q", PLAN, FORM, results, COLUMNS, 1, 3000)
    with_spare = build_evidence("q", PLAN, FORM, results, COLUMNS, 6000, 3000)

    assert with_spare.count("EXP-") > tight.count("EXP-")
