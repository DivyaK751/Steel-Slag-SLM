import json
import re
from pathlib import Path
from typing import Any

from steel_slag_slm.config import SftDatasetSettings
from steel_slag_slm.llm.prompts import load_prompt
from steel_slag_slm.pipelines.build_sft_dataset import (
    REFUSALS,
    build_split_examples,
    cite_sentences,
    paper_split,
    run_build_sft_dataset,
    usable_pairs,
)

PROMPT = load_prompt("sft_answer")


def _settings(tmp_path: Path, **changes: Any) -> SftDatasetSettings:
    values: dict[str, Any] = {
        "qa_dir": tmp_path / "qa", "general_dir": tmp_path / "general",
        "output_dir": tmp_path / "sft", "prompt_name": "sft_answer",
        "val_percent": 5, "test_percent": 5, "distractor_questions": 2,
        "refusal_fraction": 0.5, "seed": 1,
    }  # fmt: skip
    return SftDatasetSettings(**(values | changes))


def _pair(question: str, scope: str = "paper_specific", **changes: Any) -> dict[str, Any]:
    pair = {
        "question": question, "answer": f"Answer to {question} on slag.", "type": "result",
        "difficulty": "recall", "style": "technical", "scope": scope,
        "evidence": [f"Evidence for {question}"], "evidence_found": [True],
    }  # fmt: skip
    return pair | changes


def _paper(paper_id: str, questions: list[dict[str, Any]]) -> dict[str, Any]:
    return {"paper_id": paper_id, "title": f"Title {paper_id}", "questions": questions}


def test_paper_split_is_stable_and_roughly_proportional() -> None:
    splits = [paper_split(f"W{number}", 5, 5) for number in range(2000)]

    assert splits == [paper_split(f"W{number}", 5, 5) for number in range(2000)]
    assert 0.85 < splits.count("train") / 2000 < 0.95


def test_usable_pairs_keeps_on_topic_pairs_trainable_as_they_are() -> None:
    paper = _paper("W1", [
        _pair("kept"),
        _pair("made up", evidence_found=[False, False]),
        _pair("japanese", evidence=["転炉スラグに含まれるf・CaOと水が反応して水酸化カルシウム"]),
        _pair("japanese but general", scope="general",
              evidence=["転炉スラグに含まれるf・CaOと水が反応して水酸化カルシウム"]),
        _pair("number from elsewhere", answer="Slag mortar reached 42.5 MPa.",
              evidence=["Strength rose with slag content."]),
        _pair("general with a number", scope="general", answer="Slag mortar: 40 MPa.",
              evidence=["Slag mortar reached 40 MPa."]),
        _pair("number in evidence", answer="Slag mortar reached 42.5 MPa.",
              evidence=["The mortar reached 42.5 MPa at 28 days."]),
        _pair("off topic", answer="Steel fibers bridge cracks."),
    ])  # fmt: skip

    assert [index for index, _ in usable_pairs(paper)] == [0, 3, 6]


def test_cite_sentences_labels_the_sentence_a_passage_supports() -> None:
    answer = "The slag held 45.2 wt% CaO. Free lime causes expansion."
    passages = {"P2": "BOF slag contained 45.2 wt% CaO and 20 wt% FeO."}

    assert cite_sentences(answer, passages) == (
        "The slag held 45.2 wt% CaO [P2]. Free lime causes expansion."
    )


def test_cite_sentences_puts_every_label_last_when_nothing_matches() -> None:
    assert cite_sentences("It expands.", {"P1": "unrelated", "P3": "other"}) == (
        "It expands [P1][P3]."
    )


def test_grounded_examples_mix_in_distractors_and_cite_the_evidence(tmp_path: Path) -> None:
    papers = [_paper("W1", [_pair(f"question {n}") for n in range(4)] + [_pair("gen", "general")])]

    examples = build_split_examples(
        papers, PROMPT, _settings(tmp_path, refusal_fraction=0), "train"
    )

    kinds = sorted(example.kind for example in examples)
    assert kinds == ["general", "grounded", "grounded", "grounded", "grounded"]
    grounded = next(example for example in examples if example.id == "W1-q00")
    user, answer = grounded.messages[1].content, grounded.messages[2].content
    assert user.count("[P") == 3  # its own passage plus two distractors
    assert "Evidence for question 0" in user and "<question>" in user
    own_block = next(block for block in user.split("\n\n") if "Evidence for question 0" in block)
    label = re.search(r"\[P\d\]", own_block)
    assert label is not None and answer.endswith(f"{label.group()}.")
    general = next(example for example in examples if example.kind == "general")
    assert general.messages[1].content == "gen"


def test_refusals_use_another_papers_sources(tmp_path: Path) -> None:
    papers = [_paper(f"W{p}", [_pair(f"p{p} question {n}") for n in range(3)]) for p in (1, 2)]

    examples = build_split_examples(papers, PROMPT, _settings(tmp_path), "train")

    refusals = [example for example in examples if example.kind == "refusal"]
    assert len(refusals) == 3  # half of 6 grounded
    for refusal in refusals:
        other = "W2" if refusal.paper_id == "W1" else "W1"
        assert f"Title {other}" in refusal.messages[1].content
        assert f"Title {refusal.paper_id}" not in refusal.messages[1].content
        assert refusal.messages[2].content in REFUSALS


def test_run_writes_one_jsonl_per_split(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    settings.qa_dir.mkdir()
    for number in range(30):
        paper = _paper(f"W{number}", [_pair(f"q{n}") for n in range(3)])
        (settings.qa_dir / f"W{number}.json").write_text(json.dumps(paper))

    report = run_build_sft_dataset(settings, PROMPT)

    written = {
        split: [json.loads(line) for line in (settings.output_dir / f"{split}.jsonl").open()]
        for split in ("train", "val", "test")
    }
    assert sum(report.papers.values()) == 30
    assert sum(len(rows) for rows in written.values()) == sum(
        counts.total() for counts in report.examples.values()
    )
    assert report.pairs_dropped == 0
    assert [m["role"] for m in written["train"][0]["messages"]] == ["system", "user", "assistant"]


def test_run_adds_general_rewrites_without_numbers(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    settings.qa_dir.mkdir()
    settings.general_dir.mkdir()
    (settings.qa_dir / "W1.json").write_text(json.dumps(_paper("W1", [_pair("q0")])))
    rewrite = {"type": "result", "difficulty": "recall", "style": "technical"}
    rewrites = [
        rewrite
        | {"source_index": 4, "question": "Why?", "answer": "It can.", "has_numbers": False},
        rewrite | {"source_index": 5, "question": "How?", "answer": "By 9%.", "has_numbers": False},
    ]
    (settings.general_dir / "W1.json").write_text(json.dumps({"pairs": rewrites}))

    report = run_build_sft_dataset(settings, PROMPT)

    rows = [
        json.loads(line)
        for split in ("train", "val", "test")
        for line in (settings.output_dir / f"{split}.jsonl").open()
    ]
    generalized = [row for row in rows if row["kind"] == "generalized"]
    assert [row["id"] for row in generalized] == ["W1-q04-gen"]
    assert generalized[0]["messages"][1]["content"] == "Why?"
    assert report.pairs_dropped == 0
