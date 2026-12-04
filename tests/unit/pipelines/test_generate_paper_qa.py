import json
from pathlib import Path

import pytest

from steel_slag_slm.agents.paper_qa_writer import evidence_found, normalize_passage
from steel_slag_slm.llm.prompts import PromptTemplate, load_prompt
from steel_slag_slm.pipelines.generate_paper_qa import (
    answer_extras,
    is_done,
    paper_text,
    select_papers,
)
from steel_slag_slm.schemas import KeyFact, KnowledgeQuestionSet, PaperQuestionSet, ParsedPaper

PROMPT = PromptTemplate("generate_paper_qa", 3, "d", "i", "{x}", ("x",))


def test_prompt_loads_with_its_variables() -> None:
    prompt = load_prompt("generate_paper_qa")

    assert set(prompt.variables) == {
        "paper_id", "paper_title", "paper_text", "figures", "max_questions",
    }  # fmt: skip


def test_paper_text_keeps_sections_and_tables_and_drops_back_matter() -> None:
    table = "| Oxide | wt% |\n|---|---|\n| CaO | 45.2 |"
    markdown = (
        "## 1. Introduction\n\nSteel slag is a by-product.\n\n## 2. Results\n\n"
        f"The strength was 42.3 MPa.\n\n{table}\n\n## Acknowledgements\n\nFunded by X.\n\n"
        "## References\n\n[1] A. Author, Slag, 2020.\n"
    )

    text = paper_text(ParsedPaper("W1", markdown, (table,)))

    assert "## 2. Results" in text
    assert "| CaO | 45.2 |" in text
    assert "Funded by X" not in text
    assert "A. Author" not in text


def test_evidence_matches_despite_markup_case_and_subscripts() -> None:
    source = normalize_passage("| BOF slag | **CaO** | 45.2 |\nThe CO₂ uptake was  12–15 %.")

    found = evidence_found(
        ["bof slag | cao | 45.2", "the co2 uptake was 12-15 %.", "made up"], source
    )

    assert found == [True, True, False]


def test_empty_evidence_passage_is_not_found() -> None:
    assert evidence_found(["  "], normalize_passage("anything")) == [False]


def test_select_papers_skips_unparsed_and_takes_the_shard() -> None:
    index = {f"W{number}": {"json_file_id": f"f{number}"} for number in range(1, 7)} | {
        "W9": {"status": "skipped", "json_file_id": "f9"},
        "W8": {},
    }

    assert [paper_id for paper_id, _ in select_papers(index, None, (2, 3))] == ["W2", "W5"]


def test_select_papers_rejects_unknown_ids() -> None:
    with pytest.raises(ValueError, match="W7"):
        select_papers({"W1": {"json_file_id": "f"}}, ["W1", "W7"], (1, 1))


def test_is_done_needs_the_same_prompt_version(tmp_path: Path) -> None:
    path = tmp_path / "W1.json"
    assert not is_done(path, PROMPT)

    path.write_text(json.dumps({"prompt_name": "generate_paper_qa", "prompt_version": 2}))
    assert not is_done(path, PROMPT)

    path.write_text(json.dumps({"prompt_name": "generate_paper_qa", "prompt_version": 3}))
    assert is_done(path, PROMPT)


def test_knowledge_prompt_fills_the_same_fields_as_the_pairs_prompt() -> None:
    knowledge = load_prompt("generate_knowledge_qa")

    assert set(knowledge.variables) == set(load_prompt("generate_paper_qa").variables)


def test_answer_extras_keep_key_facts_with_their_evidence_checked() -> None:
    answer = KnowledgeQuestionSet(
        facts=[KeyFact(id="F1", statement="s", evidence=["Free lime hydrates.", "Made up."])]
    )

    extras = answer_extras(answer, normalize_passage("Free lime hydrates. It expands."))

    assert extras == {
        "facts": [{
            "id": "F1", "statement": "s", "evidence": ["Free lime hydrates.", "Made up."],
            "evidence_found": [True, False],
        }]
    }  # fmt: skip
    assert answer_extras(PaperQuestionSet(), "") == {}
