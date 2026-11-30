from steel_slag_slm.evaluation.sft_answer_checks import check_answer


def _example(user: str) -> dict:
    return {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": ""}]}


GROUNDED = _example(
    "<sources>\n[P1] Slag A\nStrength reached 42.3 MPa.\n\n[P2] Slag A\nIt was ground.\n</sources>"
    "\n\n<question>\nHow strong?\n</question>"
)


def test_grounded_answer_with_real_citation_and_backed_number_passes() -> None:
    checks = check_answer(GROUNDED, "It reached 42.3 MPa [P1].")

    assert checks == {
        "refused": False, "cited": True, "unknown_citations": [], "unbacked_numbers": []
    }  # fmt: skip


def test_grounded_answer_flags_made_up_citations_and_numbers() -> None:
    checks = check_answer(GROUNDED, "It reached 50 MPa [P3].")

    assert checks["unknown_citations"] == ["3"]
    assert checks["unbacked_numbers"] == ["50"]


def test_refusals_are_recognized() -> None:
    trained = "The sources provided do not answer this question, so I can't answer it from them."

    assert check_answer(GROUNDED, trained)["refused"]
    assert check_answer(GROUNDED, "The sources don't mention particle size.")["refused"]


def test_answer_without_sources_flags_quoted_numbers_only() -> None:
    general = _example("What limits the reactivity of BOF slag?")

    assert check_answer(general, "Its low C3S content.") == {"has_numbers": False}
    assert check_answer(general, "It reaches 30 MPa.") == {"has_numbers": True}
