from pathlib import Path
from typing import Any

import pytest

from steel_slag_slm.agents.question_writer import PassageToAsk, WrittenQuestion
from steel_slag_slm.config import ModelPrices, RerankerTrainingSettings
from steel_slag_slm.data import drive_storage
from steel_slag_slm.data.reranker_examples import (
    TrainingQuestion,
    questions_from_jsonl,
    records_to_jsonl,
)
from steel_slag_slm.llm.prompts import PromptTemplate
from steel_slag_slm.pipelines import write_reranker_questions as pipeline
from steel_slag_slm.schemas import Chunk, SearchQuestion, TokenUsage

PROMPT = PromptTemplate("p", 3, "d", "i", "{passage}", ("passage",))
TABLE = "Table 1. Oxides\n| CaO | 45.2 |"
DESCRIPTION = "Oxide composition of BOF slag by XRF."


def _settings(tmp_path: Path, **overrides: Any) -> RerankerTrainingSettings:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("W9\n")
    values: dict[str, Any] = {
        "model": "m",
        "temperature": 0.0,
        "prompt_name": "p",
        "max_concurrency": 2,
        "call_timeout_s": 5,
        "prices": ModelPrices(input_usd_per_million=1.0, output_usd_per_million=1.0),
        "excluded_corpora": [corpus],
        "dev_share": 0.5,
        "seed": 1,
        "questions_per_paper": {"table": 1, "text": 1},
        "min_passage_chars": 10,
        "drive_folder_name": "_training",
        "questions_file_name": "questions.jsonl",
    }
    return RerankerTrainingSettings(**{**values, **overrides})


def _paper(paper_id: str, title: str = "BOF slag study") -> list[Chunk]:
    intro = "Steel slag is a by-product of steelmaking."
    return [
        Chunk(paper_id, "text", "Intro", intro, 0, paper_title=title),
        Chunk(paper_id, "table", "2. Materials", f"{TABLE}\n{DESCRIPTION}", 1, paper_title=title,
              description_lines=(DESCRIPTION,)),
        Chunk(paper_id, "text", "Refs", "[1] A.", 2, paper_title=title),
    ]  # fmt: skip


def _answer_with(monkeypatch: pytest.MonkeyPatch, answers: dict[str, Any]) -> list[PassageToAsk]:
    """Answer each passage by its kind (an exception is raised); return the passages asked."""
    asked: list[PassageToAsk] = []

    async def fake_write(_runner: object, _prompt: object, passage: PassageToAsk, _t: float) -> Any:
        asked.append(passage)
        answer = answers[passage.kind]
        if isinstance(answer, Exception):
            raise answer
        return WrittenQuestion(answer, TokenUsage(input_tokens=1000, output_tokens=0))

    monkeypatch.setattr(pipeline, "write_question", fake_write)
    return asked


def _run(tmp_path: Path, chunks: list[Chunk], **kwargs: Any) -> pipeline.QuestionWritingReport:
    settings = kwargs.pop("settings", _settings(tmp_path))
    return pipeline.run_question_writing(
        None,
        "folder",
        chunks,
        object(),
        PROMPT,
        settings,
        **kwargs,  # type: ignore[arg-type]
    )


def test_paper_split_is_stable_and_near_the_dev_share() -> None:
    splits = [pipeline.paper_split(f"W{i}", 0.1, seed=13) for i in range(2000)]
    assert splits == [pipeline.paper_split(f"W{i}", 0.1, seed=13) for i in range(2000)]
    assert 0.07 < splits.count("dev") / len(splits) < 0.13


def test_pick_passages_skips_short_chunks_and_repeats_the_same_pick() -> None:
    chunks = _paper("W1") + [Chunk("W1", "text", "", "Free lime made the slag expand.", 3)]

    picked = pipeline.pick_passages(chunks, {"table": 2, "text": 1, "figure": 1}, 10, seed=1)

    assert [c.kind for c in picked].count("table") == 1  # the paper has only one table
    assert [c.kind for c in picked].count("text") == 1
    assert all(c.position != 2 for c in picked)  # "[1] A." is too short to ask about
    assert picked == pipeline.pick_passages(chunks, {"table": 2, "text": 1, "figure": 1}, 10, 1)
    assert picked == sorted(picked, key=lambda chunk: chunk.position)


@pytest.mark.parametrize(
    ("question", "answer", "outcome"),
    [
        ("What CaO content did the BOF slag have?", "45.2", "written"),
        ("", "", "nothing_to_ask"),
        ("What CaO content did the BOF slag have?", "45", "answer_not_in_passage"),
        ("Was the CaO content of the BOF slag 45.2?", "45.2", "answer_in_question"),
    ],
)
def test_check_question_keeps_only_answers_printed_in_the_passage(
    question: str, answer: str, outcome: str
) -> None:
    written = WrittenQuestion(SearchQuestion(question=question, answer=answer), TokenUsage())
    assert pipeline.check_question(written, TABLE) == outcome
    assert pipeline.check_question(WrittenQuestion(None, TokenUsage()), TABLE) == "no_answer"


def test_run_asks_new_papers_only_and_saves_checked_questions(
    tmp_path: Path, fake_drive: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    done = TrainingQuestion("W2", 1, "table", "train", "q", "45.2", "p", 3)
    drive_storage.write_text_file(None, "folder", "questions.jsonl", records_to_jsonl([done]))
    asked = _answer_with(monkeypatch, {
        "table": SearchQuestion(question="What CaO content did BOF slag have?", answer="45.2"),
        "text": SearchQuestion(question="", answer=""),
    })  # fmt: skip
    chunks = _paper("W1") + _paper("W2") + _paper("W3", title="") + _paper("W9")

    report = _run(tmp_path, chunks)

    assert {passage.paper_title for passage in asked} == {"BOF slag study"}
    assert len(asked) == 2  # W1's table and its one long text chunk
    table_asked = next(passage for passage in asked if passage.kind == "table")
    assert table_asked.passage == TABLE  # Gemini reads the paper's words, not the description
    saved = questions_from_jsonl(drive_storage.read_text_file(None, "folder", "questions.jsonl"))
    assert saved == report.questions
    assert saved[0] == done
    new = saved[1]
    assert (new.paper_id, new.position, new.answer, new.prompt_version) == ("W1", 1, "45.2", 3)
    assert new.passage == f"BOF slag study\n2. Materials\n{TABLE}\n{DESCRIPTION}"
    assert new.split == pipeline.paper_split("W1", 0.5, 1)
    assert report.outcomes["written"] == 1
    assert report.outcomes["nothing_to_ask"] == 1
    assert report.outcomes["papers_in_test_corpora"] == 1
    assert report.outcomes["papers_already_done"] == 1
    assert report.outcomes["papers_without_title"] == 1
    assert report.spent_usd == pytest.approx(0.002)


def test_run_stops_at_the_budget_after_a_batch(
    tmp_path: Path, fake_drive: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline, "PAPERS_PER_BATCH", 1)
    nothing = SearchQuestion(question="", answer="")
    _answer_with(monkeypatch, {"table": nothing, "text": nothing})

    report = _run(tmp_path, _paper("W1") + _paper("W2"), max_run_usd=0.001)

    assert report.outcomes["papers_asked"] == 1
    assert report.stop_reason == "reached the $0.00 Gemini budget for this run"


def test_run_stops_when_every_gemini_call_of_a_batch_fails(
    tmp_path: Path, fake_drive: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline, "PAPERS_PER_BATCH", 1)
    denied = PermissionError("403 PERMISSION_DENIED")
    _answer_with(monkeypatch, {"table": denied, "text": denied})

    report = _run(tmp_path, _paper("W1") + _paper("W2"))

    assert report.outcomes["papers_asked"] == 1
    assert report.outcomes["failed"] == 2
    assert report.stop_reason == "every Gemini call of a batch failed; check Gemini access"
    assert report.questions == []


def test_run_rejects_a_max_papers_below_one(tmp_path: Path, fake_drive: Any) -> None:
    with pytest.raises(ValueError, match="max_papers"):
        _run(tmp_path, _paper("W1"), max_papers=0)


def test_summary_counts_splits_and_warns_when_the_index_has_no_descriptions() -> None:
    question = TrainingQuestion("W1", 1, "table", "dev", "q", "45.2", "p", 3)
    report = pipeline.QuestionWritingReport([question], spent_usd=0.5, stop_reason="budget")
    report.outcomes.update({"papers_asked": 1, "written": 1})
    undescribed = [Chunk("W1", "table", "", TABLE, 1)]

    summary = pipeline.format_question_summary(report, _paper("W1"))
    warned = pipeline.format_question_summary(report, undescribed)

    assert "1 saved: train 0, dev 1; table 1, figure 0, text 0" in summary
    assert "with a description: 1 of 1" in summary
    assert "      1  question kept" in summary
    assert "Gemini cost: about $0.50" in summary
    assert "Stopped early: budget; rerun to continue" in summary
    assert "Warning" not in summary
    assert "Warning: no table chunk has a description" in warned
