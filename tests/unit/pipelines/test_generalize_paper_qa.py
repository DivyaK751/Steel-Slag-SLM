import json
from pathlib import Path
from typing import Any

import pytest

from steel_slag_slm.agents.runner import StructuredAnswer
from steel_slag_slm.config import PaperQaGeneralSettings
from steel_slag_slm.llm.prompts import load_prompt
from steel_slag_slm.pipelines import generalize_paper_qa
from steel_slag_slm.pipelines.generalize_paper_qa import (
    papers_to_generalize,
    rewrites_to_keep,
    run_generalize_paper_qa,
)
from steel_slag_slm.schemas import GeneralizedPair, GeneralizedPairSet, TokenUsage

PROMPT = load_prompt("generalize_paper_qa")


def _pair(answer: str, evidence: str, scope: str = "paper_specific") -> dict[str, Any]:
    return {
        "question": "Q on slag?", "answer": answer, "type": "result", "difficulty": "recall",
        "style": "technical", "scope": scope, "evidence": [evidence], "evidence_found": [True],
    }  # fmt: skip


def _write_papers(qa_dir: Path) -> None:
    qa_dir.mkdir()
    unbacked = _pair("It reached 42.5 MPa.", "Strength rose with slag.")
    backed = _pair("It reached 42.5 MPa.", "It reached 42.5 MPa at 28 days.")
    papers = {"W1": [backed, unbacked, _pair("Slag expands.", "x", "general")], "W2": [backed]}
    for paper_id, questions in papers.items():
        record = {"paper_id": paper_id, "title": f"T{paper_id}", "questions": questions}
        (qa_dir / f"{paper_id}.json").write_text(json.dumps(record))


def test_papers_to_generalize_sends_only_unbacked_paper_specific_pairs(tmp_path: Path) -> None:
    _write_papers(tmp_path / "qa")

    jobs = papers_to_generalize(tmp_path / "qa")

    assert [(paper["paper_id"], [i for i, _ in pairs]) for paper, pairs in jobs] == [("W1", [1])]
    with pytest.raises(ValueError, match="W9"):
        papers_to_generalize(tmp_path / "qa", ["W9"])


def test_rewrites_to_keep_drops_skipped_unknown_and_empty() -> None:
    sources = {1: _pair("a", "b"), 2: _pair("a", "b")}
    rewrites = [
        {"index": 1, "keep": True, "question": "Why?", "answer": "Strength can fall by 10%."},
        {"index": 2, "keep": False, "question": "", "answer": ""},
        {"index": 7, "keep": True, "question": "Q", "answer": "A"},
        {"index": 2, "keep": True, "question": " ", "answer": "A"},
    ]

    kept = rewrites_to_keep(rewrites, sources)

    assert [(r["source_index"], r["problems"], r["type"]) for r in kept] == [
        (1, ["number"], "result")
    ]


def test_run_writes_one_file_per_paper_and_skips_it_next_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_papers(tmp_path / "qa")
    calls: list[str] = []

    async def fake_generalize(runner: Any, prompt: Any, fields: dict[str, str], timeout_s: float):
        calls.append(fields["paper_title"])
        index = json.loads(fields["pairs"])[0]["index"]
        pair = GeneralizedPair(index=index, keep=True, question="Why?", answer="It can rise.")
        return StructuredAnswer(GeneralizedPairSet(pairs=[pair]), TokenUsage())

    monkeypatch.setattr(generalize_paper_qa, "generalize_paper_qa", fake_generalize)
    settings = PaperQaGeneralSettings(
        model="m", temperature=0, prompt_name="generalize_paper_qa", max_concurrency=2,
        call_timeout_s=10, prices={"input_usd_per_million": 1, "output_usd_per_million": 1},
        qa_dir=tmp_path / "qa", output_dir=tmp_path / "out",
    )  # fmt: skip

    report = run_generalize_paper_qa(None, PROMPT, settings, settings.output_dir)  # type: ignore[arg-type]
    again = run_generalize_paper_qa(None, PROMPT, settings, settings.output_dir)  # type: ignore[arg-type]

    record = json.loads((settings.output_dir / "W1.json").read_text())
    assert [pair["answer"] for pair in record["pairs"]] == ["It can rise."]
    assert (report.pairs_sent, report.pairs_kept, calls) == (1, 1, ["TW1"])
    assert again.outcomes["already_done"] == 1
