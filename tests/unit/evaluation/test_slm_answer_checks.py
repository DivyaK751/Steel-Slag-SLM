from steel_slag_slm.evaluation.slm_answer_checks import (
    check_answer,
    cited_evidence,
    label_papers,
    split_background,
    tidy_answer,
)

EVIDENCE = """# Question
How much free lime is in EAF slag?

## Slags matching the question
[S1] W111 MAT-0001 (EAF): Slag study (2020). A. Wang. https://doi.org/x

## 7 Durability
- [S1 EXP-0004 / Mix 20%] Free CaO: 0.96 % (p. 6)

## Paper passages

[P1] Ageing of slag, 4. CONCLUSIONS (W222, text)
The free lime (<0.1%) and chloride (0%) concentrations were very low.
"""
GOOD = (
    "Free lime was low: 0.96% [S1] (Wang et al., 2020) in one slag and under 0.1% in "
    "another [P1].\n\nConfidence: medium - two papers, on different slags."
)


def test_a_sound_answer_has_no_problems() -> None:
    checks = check_answer(GOOD, EVIDENCE)

    assert checks.problems == []
    assert checks.confidence == "medium"
    assert checks.cited_papers == 2
    assert checks.unbacked_numbers == []


def test_label_brackets_and_the_confidence_dash_are_tidied() -> None:
    answer = "It was 0.96% [S1 EXP-0004 / Mix 20%] and low [S1, P1].\n**Confidence:** Low – thin"

    assert tidy_answer(answer) == "It was 0.96% [S1] and low [S1][P1].\nConfidence: low - thin"


def test_unknown_labels_and_a_missing_confidence_line_are_problems() -> None:
    checks = check_answer("Free lime was 0.96% [S1], as [P7] also shows for the slag.", EVIDENCE)

    assert checks.unknown_labels == ["P7"]
    assert len(checks.problems) == 2


def test_high_confidence_needs_two_papers() -> None:
    answer = "Free lime was 0.96% [S1] (Wang et al., 2020) in this slag.\nConfidence: high - clear"

    assert check_answer(answer, EVIDENCE).problems == [
        "confidence: high, but the answer cites fewer than two papers"
    ]


def test_numbers_missing_from_the_evidence_are_listed_for_the_judge() -> None:
    answer = "Free lime was 0.96% [S1], about 10 times the other slag's [P1].\nConfidence: low - x"

    checks = check_answer(answer, EVIDENCE)

    assert checks.unbacked_numbers == ["10"]
    assert checks.problems == []


def test_the_background_paragraph_must_hold_no_values() -> None:
    background = "General background (not from the sources): free lime hydrates and swells."
    answer = f"The evidence does not say [P1].\n\n{background}\n\nConfidence: low - background"

    assert split_background(answer)[1] == background
    assert check_answer(answer, EVIDENCE).problems == []
    with_number = answer.replace("swells", "swells by 10%")
    assert check_answer(with_number, EVIDENCE).background_has_values


def test_labels_are_mapped_to_their_papers() -> None:
    assert label_papers(EVIDENCE) == {"S1": "W111", "P1": "W222"}


def test_a_number_written_differently_but_equal_is_backed() -> None:
    answer = "Free lime was 0.960% [S1] and 0.00% chloride [P1].\nConfidence: medium - two papers"

    assert check_answer(answer, EVIDENCE).unbacked_numbers == []


def test_the_judge_reads_only_the_cited_evidence() -> None:
    evidence = EVIDENCE + "\n[P2] Other study, RESULTS (W333, text)\nUnrelated findings.\n"

    cut = cited_evidence(evidence, ["P2"])

    assert "[P2] Other study" in cut and "How much free lime" in cut
    assert "[P1]" not in cut and "[S1]" not in cut and "## 7 Durability" not in cut
