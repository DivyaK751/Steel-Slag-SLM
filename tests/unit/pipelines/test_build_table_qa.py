import json
from pathlib import Path
from typing import Any

from steel_slag_slm.agents.table_question_writer import key_quote, write_table_questions
from steel_slag_slm.data.slag_catalogue import SlagCatalogueEntry
from steel_slag_slm.llm.prompts import load_prompt
from steel_slag_slm.pipelines.build_sft_evidence import read_knowledge_questions
from steel_slag_slm.pipelines.build_table_qa import (
    checked_questions,
    paper_order,
    paper_tables,
    run_table_qa,
    summarize_table_qa,
)
from steel_slag_slm.rag.slag_lookup import SheetRow, SlagEvidence, SlagLookup, lookup_of

STRENGTH = "6 Concrete Performance"
ENTRY = SlagCatalogueEntry(
    "W1", "MAT-0001", None, "BOF", {"cao_pct": 38.0}, (), 95.0, True, (), None
)


def _lookup(with_results: bool = True) -> SlagLookup:
    values = {"Compressive_Strength_28d": "42.5 MPa", "Replacement_Level": "20 %"}
    rows = {STRENGTH: [SheetRow(STRENGTH, "W1", "MAT-0001", None, None, values, {})]}
    return lookup_of([SlagEvidence("S1", ENTRY, None, rows if with_results else {})])


class FakeModel:
    def __init__(self, questions: list[dict[str, Any]]) -> None:
        self.questions = questions
        self.users: list[str] = []

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        self.users.append(user)
        return {"questions": self.questions}


GOOD = {
    "question": "What 28-day strength do concretes with 20% BOF slag reach?",
    "angle": "recall",
    "values": ["42.5 MPa", "20 %"],
}
INVENTED = {"question": "And at 90 days?", "angle": "recall", "values": ["51.0 MPa"]}


def test_only_questions_whose_numbers_are_all_in_the_tables_are_kept() -> None:
    tables = paper_tables(_lookup(), 20000)

    kept = checked_questions([GOOD, INVENTED], tables)

    assert kept == [
        {
            "question": GOOD["question"],
            "angle": "recall",
            "scope": "general",
            "evidence": ["Table data reports: 42.5 MPa; 20 %"],
        }
    ]


def test_the_writer_asks_for_the_count_and_drops_questions_without_values() -> None:
    model = FakeModel([GOOD, {"question": "Is it good?", "angle": "recall", "values": []}])

    questions = write_table_questions("tables", 3, model, load_prompt("generate_table_qa"))

    assert questions == [GOOD]
    assert "Write up to 3 questions." in model.users[0]


def test_a_run_writes_files_step_b_reads_and_skips_papers_without_results(
    tmp_path: Path,
) -> None:
    lookups = {"W1": _lookup(), "W2": _lookup(with_results=False)}

    outcomes = run_table_qa(
        ["W1", "W2"], lookups.__getitem__, lambda _: [GOOD, INVENTED], tmp_path, 5, 20000
    )

    assert outcomes == {"written": 1, "questions": 1, "rejected": 1, "no result rows": 1}
    questions = read_knowledge_questions(tmp_path, "table")
    assert [(q.id, q.source) for q in questions] == [("W1-t0", "table")]
    assert questions[0].key_passages == (key_quote(GOOD["values"]),)
    assert json.loads((tmp_path / "W2.json").read_text())["questions"] == []
    assert summarize_table_qa(tmp_path)[0] == "2 papers looked at, 1 with questions: 1 questions"


def test_a_rerun_skips_written_papers_and_stops_at_max_papers(tmp_path: Path) -> None:
    asked: list[str] = []

    def ask(tables: str) -> list[dict[str, Any]]:
        asked.append(tables)
        return [GOOD]

    run_table_qa(["W1"], lambda _: _lookup(), ask, tmp_path, 5, 20000)
    outcomes = run_table_qa(["W1", "W3", "W4"], lambda _: _lookup(), ask, tmp_path, 1, 20000)

    assert outcomes["written"] == 1 and len(asked) == 2
    assert not (tmp_path / "W4.json").exists()


def test_long_tables_are_cut_at_a_line_and_papers_keep_a_fixed_order() -> None:
    text = paper_tables(_lookup(), 60)

    assert len(text) <= 60 and not text.endswith(" ")
    assert paper_order(["W2", "W1", "W3"]) == paper_order(["W3", "W1", "W2"])
