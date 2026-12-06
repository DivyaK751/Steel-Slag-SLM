from typing import Any

from steel_slag_slm.agents.training_answer import AnswerPrompts
from steel_slag_slm.llm.prompts import load_prompt
from steel_slag_slm.pipelines.build_sft_answers import (
    Attempt,
    answer_record,
    answer_with_checks,
    select_records,
    summarize_answers,
)

EVIDENCE = """## Slags matching the question
[S1] W111 MAT-0001 (EAF): Slag study (2020). A. Wang.
- [S1 EXP-0004 / Mix 20%] Free CaO: 0.96 % (p. 6)

## Paper passages

[P1] Ageing of slag, 4. CONCLUSIONS (W222, text)
The free lime (<0.1%) concentration was very low.
"""
GOOD = "Free lime was 0.96% [S1] (Wang et al., 2020) and under 0.1% [P1].\nConfidence: medium - x"
PROMPTS = AnswerPrompts(
    answer=load_prompt("answer_question_slm"),
    target=load_prompt("sft_answer_target"),
    revision=load_prompt("sft_answer_revision"),
    judge=load_prompt("judge_sft_answer"),
)


class FakeWriter:
    def __init__(self, answers: list[str]) -> None:
        self.answers = answers
        self.users: list[str] = []

    def complete_text(self, system: str, user: str, temperature: float = 0.0) -> str:
        self.users.append(user)
        return self.answers[len(self.users) - 1]


class FakeJudge:
    def __init__(self, replies: list[list[dict[str, str]]]) -> None:
        self.replies = replies
        self.calls = 0

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        return {"problems": self.replies[self.calls - 1]}


def test_a_sound_first_answer_is_kept_after_one_judge_call() -> None:
    writer, judge = FakeWriter([GOOD]), FakeJudge([[]])

    attempts = answer_with_checks("How much free lime?", EVIDENCE, writer, judge, PROMPTS, 0.2, 2)

    assert [a.problems for a in attempts] == [[]]
    assert attempts[0].confidence == "medium"
    assert judge.calls == 1


def test_a_code_check_failure_is_rewritten_without_asking_the_judge() -> None:
    writer = FakeWriter(["Free lime was 0.96% [S9] in the slag studied.", GOOD])
    judge = FakeJudge([[]])

    attempts = answer_with_checks("How much free lime?", EVIDENCE, writer, judge, PROMPTS, 0.2, 2)

    assert len(attempts) == 2 and attempts[-1].problems == []
    assert judge.calls == 1  # only the rewrite was judged
    assert "<previous_answer>" in writer.users[1] and "S9" in writer.users[1]


def test_an_answer_still_failing_after_the_last_attempt_keeps_its_problems() -> None:
    problem = {"kind": "unsupported", "detail": "'under 0.1%' is not in [P1]"}
    writer, judge = FakeWriter([GOOD, GOOD]), FakeJudge([[problem], [problem]])

    attempts = answer_with_checks("How much free lime?", EVIDENCE, writer, judge, PROMPTS, 0.2, 2)

    assert attempts[-1].problems == ["unsupported: 'under 0.1%' is not in [P1]"]


def test_records_report_kept_and_dropped_answers() -> None:
    evidence_record = {"id": "W1-k0", "paper_id": "W1", "question": "q", "angle": "recall"}
    evidence_record |= {"scope": "paper_specific", "variant": "key_in", "evidence": EVIDENCE}
    kept = answer_record(
        evidence_record, [Attempt("bad", ["other: x"]), Attempt(GOOD, [], "medium")]
    )
    dropped = answer_record(evidence_record, [Attempt("bad", ["confidence: none"])])

    assert kept["status"] == "kept" and kept["attempts"] == 2 and "evidence" not in kept
    assert dropped["status"] == "dropped"
    assert (
        summarize_answers([kept, dropped])[0] == "2 answers: 1 kept (1 after a rewrite), 1 dropped"
    )
    assert (
        summarize_answers([kept, dropped])[-1] == "problems in first answers: other 1, confidence 1"
    )


def test_the_judge_prompt_takes_the_unbacked_numbers() -> None:
    assert PROMPTS.judge.variables == ("question", "evidence", "answer", "unbacked_numbers")


def test_a_capped_selection_keeps_rare_angles_and_is_stable() -> None:
    records = [{"id": f"W{i}-k0", "angle": "calculate" if i < 2 else "recall"} for i in range(10)]

    chosen = select_records(records, 4, always=["calculate"])

    assert len(chosen) == 4
    assert {r["id"] for r in chosen} >= {"W0-k0", "W1-k0"}
    assert chosen == select_records(list(reversed(records)), 4, always=["calculate"])
    assert select_records(records, None) == records
