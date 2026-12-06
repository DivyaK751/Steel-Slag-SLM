from collections import Counter

from steel_slag_slm.llm.prompts import load_prompt
from steel_slag_slm.pipelines.build_sft_v2_dataset import (
    build_examples,
    in_val,
    is_plain,
    summarize_examples,
)

PROMPT = load_prompt("answer_question_slm")


def _answer(record_id: str, text: str = "Free lime was 0.96% [S1].", status: str = "kept"):
    return {
        "id": record_id,
        "paper_id": record_id.split("-")[0],
        "question": "How much free lime?",
        "answer": text,
        "status": status,
    }


def _evidence(record_id: str, variant: str = "key_in", source: str | None = None):
    record = {"id": record_id, "status": "ok", "variant": variant, "evidence": "[S1] rows"}
    return record | ({"source": source} if source else {})


def test_examples_hold_the_served_prompt_question_evidence_and_answer() -> None:
    train, val, left_out = build_examples(
        [_answer("W1-k0")], [_evidence("W1-k0")], [], PROMPT, val_percent=0
    )

    (example,) = train
    system, user, assistant = example["messages"]
    assert system == {"role": "system", "content": PROMPT.instruction}
    assert "How much free lime?" in user["content"] and "[S1] rows" in user["content"]
    assert assistant["content"] == "Free lime was 0.96% [S1]."
    assert example["kind"] == "key_in" and val == [] and left_out == Counter()


def test_kinds_and_what_is_left_out() -> None:
    answers = [
        _answer("W1-t0"),
        _answer("W1-k1"),
        _answer("W1-k2", status="dropped"),
        _answer("W1-k3", "### Heading\nText"),
        _answer("W1-k4"),
    ]
    evidence = [_evidence("W1-t0", source="table"), _evidence("W1-k1", "paper_out")]
    small_talk = [
        {
            "id": "chat-0",
            "question": "hi",
            "evidence": "# Question\nhi",
            "answer": "Hello!",
            "status": "kept",
        }
    ]

    train, _, left_out = build_examples(answers, evidence, small_talk, PROMPT, val_percent=0)

    assert [e["kind"] for e in train] == ["table", "paper_out", "small_talk"]
    assert left_out == {
        "dropped by the checks": 1,
        "headings or LaTeX": 1,
        "no evidence record": 1,
    }
    assert summarize_examples(train, [], left_out)[0] == "3 train and 0 val examples"


def test_whole_papers_go_to_val() -> None:
    papers = [f"W{n}" for n in range(200)]
    held = [p for p in papers if in_val(p, 5)]
    answers = [_answer(f"{p}-k0") for p in papers] + [_answer(f"{p}-k1") for p in papers]
    evidence = [_evidence(a["id"]) for a in answers]

    _, val, _ = build_examples(answers, evidence, [], PROMPT, val_percent=5)

    assert 0 < len(held) < 30
    assert sorted(e["id"] for e in val) == sorted(f"{p}-k{i}" for p in held for i in (0, 1))


def test_plain_answers_have_no_headings_or_latex() -> None:
    assert is_plain("CaO was 40% and SO3 0.5%. Costs fell to 997.4 NT$/m3.")
    assert not is_plain("## Results\nCaO was 40%.")
    assert not is_plain(r"The ratio is \frac{a}{b}.")
