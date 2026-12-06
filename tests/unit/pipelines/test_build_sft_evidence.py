import json

from steel_slag_slm.agents.question_form import QuestionForm
from steel_slag_slm.agents.router import RoutePlan, ToolCall, ToolResults
from steel_slag_slm.data.slag_catalogue import SlagCatalogueEntry
from steel_slag_slm.pipelines.build_sft_evidence import (
    TrainingQuestion,
    build_record,
    covering_hits,
    holds,
    is_covered,
    read_knowledge_questions,
    variant_of,
    with_key_passages,
    without_paper,
)
from steel_slag_slm.pipelines.prepare_evidence import PreparedEvidence
from steel_slag_slm.rag.search import SearchHit
from steel_slag_slm.rag.slag_lookup import SlagEvidence, SlagLookup
from steel_slag_slm.schemas import Chunk

KEY = "Ageing was most effective in the first 45 days, after which the values flattened."
OTHER = "Free lime hydrates to portlandite with a large increase in volume."


def _hit(paper: str, text: str, position: int) -> SearchHit:
    return SearchHit(0.5, Chunk(paper, "text", "Results", text, position))


def _question(question_id: str = "W1-k0") -> TrainingQuestion:
    return TrainingQuestion(question_id, "W1", "Is 45 days of ageing enough?", "apply", "general",
                            (KEY,))  # fmt: skip


def _prepared(hits: list[SearchHit]) -> PreparedEvidence:
    form = QuestionForm(message_type="question", search_query="ageing EAF slag")
    plan = RoutePlan((ToolCall("paper_search"),), reply_only=False, profile=None, notes=())
    evidence = "\n".join(hit.chunk.text for hit in hits)
    return PreparedEvidence(form, plan, ToolResults(passages=hits), evidence)


def _id_with(variant: str) -> str:
    return next(f"W1-k{i}" for i in range(500) if variant_of(f"W1-k{i}", 20) == variant)


def test_a_quote_matches_text_that_lost_its_symbols() -> None:
    quote = "the monoclinic -polymorph to the orthorhombic -polymorph causes a volume expansion."
    parsed = "The monoclinic β-polymorph to the orthorhombic γ‑polymorph causes a volume expansion."

    assert is_covered(quote, parsed)
    assert not is_covered(quote, "Something else entirely about slag cement and its strength.")


def test_about_one_question_in_five_loses_its_paper() -> None:
    variants = [variant_of(f"W{i}-k{j}", 20) for i in range(50) for j in range(20)]

    assert 0.15 < variants.count("paper_out") / len(variants) < 0.25


def test_missing_key_passages_are_added_among_the_top_ones() -> None:
    results = ToolResults(passages=[_hit("W9", OTHER, i) for i in range(3)])
    candidates = [_hit("W1", "Unrelated methods text about sieves.", 0), _hit("W1", KEY, 7)]

    updated, added, unmatched = with_key_passages(results, candidates, [KEY], 3, "W1-k0")

    assert (added, unmatched) == (1, 0)
    assert len(updated.passages) == 3
    assert any(hit.chunk.position == 7 for hit in updated.passages)


def test_key_in_record_adds_the_passage_the_search_missed() -> None:
    question = _question(_id_with("key_in"))
    prepared = _prepared([_hit("W9", OTHER, 0)])

    record = build_record(question, prepared, lambda *_: [_hit("W1", KEY, 3)], 15, 9000, 20)

    assert record["variant"] == "key_in"
    assert record["found_by_search"] is False
    assert record["passages_added"] == 1
    assert record["key_in_evidence"] is True
    assert "45 days" in record["evidence"]


def test_paper_out_record_drops_every_passage_of_its_paper() -> None:
    question = _question(_id_with("paper_out"))
    prepared = _prepared([_hit("W1", KEY, 3), _hit("W9", OTHER, 0)])

    record = build_record(question, prepared, lambda *_: [], 15, 9000, 20)

    assert record["variant"] == "paper_out"
    assert record["found_by_search"] is True
    assert record["evidence_papers"] == ["W9"]
    assert record["key_in_evidence"] is False


def test_questions_are_read_with_stable_ids(tmp_path) -> None:
    paper = {"paper_id": "W5", "questions": [
        {"question": "Why?", "angle": "explain", "scope": "general", "evidence": ["A."]},
    ]}  # fmt: skip
    (tmp_path / "W5.json").write_text(json.dumps(paper))

    [question] = read_knowledge_questions(tmp_path)

    assert question.id == "W5-k0"
    assert question.key_passages == ("A.",)


def test_paper_out_drops_the_papers_table_slags_too() -> None:
    def slag(paper: str) -> SlagEvidence:
        entry = SlagCatalogueEntry(paper, "MAT-0001", None, "EAF", {}, (), 95.0, True, (), None)
        return SlagEvidence("S1", entry, None, {})

    results = ToolResults(lookup=SlagLookup([slag("W1"), slag("W9")], [], []))

    dropped = without_paper(results, "W1")

    assert dropped is not None and dropped.lookup is not None
    assert [(s.label, s.entry.source_id) for s in dropped.lookup.slags] == [("S1", "W9")]


def test_a_passage_split_across_two_chunks_is_found_in_both() -> None:
    first = "Free lime hydrates to portlandite with a large increase in volume."
    second = "Ageing was most effective in the first 45 days, after which the values flattened."
    candidates = [_hit("W1", "Unrelated methods text.", 0), _hit("W1", "... " + first, 4),
                  _hit("W1", second + " Next part.", 5)]  # fmt: skip

    hits = covering_hits(f"{first} {second}", candidates)

    assert [hit.chunk.position for hit in hits] == [4]  # half the sentences are enough
    assert covering_hits("A quote the paper's text never had, about nothing.", candidates) == []


def test_a_key_chunk_the_length_cut_dropped_moves_up() -> None:
    results = ToolResults(passages=[_hit("W9", OTHER, i) for i in range(9)] + [_hit("W1", KEY, 7)])

    updated, placed, _ = with_key_passages(results, [_hit("W1", KEY, 7)], [KEY], 10, "W1-k0")

    assert placed == 1 and len(updated.passages) == 10
    assert [h.chunk.position for h in updated.passages].index(7) < 5


def test_a_table_read_out_as_a_sentence_is_held_by_its_numbers() -> None:
    quote = (
        "Table 1 reports: EHAE1 / 0-6 mm has Free MgO (%) of 0.90 at 0 days and 0.30 at 45 days."
    )

    assert holds(quote, "- [S1] Free_MgO_pct: 0.9 (0 d); 0.3 (45 d); size 0-6 mm")
    assert not holds(quote, "- [S1] Free_MgO_pct: 0.9 (0 d)")


def test_a_japanese_quote_is_matched_by_its_characters() -> None:
    quote = "スラグ粒子の粒径が大きくなるに従って脱水量は少なくなる。"

    assert is_covered(quote, f"前文。{quote}")
    assert not is_covered(quote, "An English passage about slag expansion and free lime content.")
