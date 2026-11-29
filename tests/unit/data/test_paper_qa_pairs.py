from typing import Any

from steel_slag_slm.data.paper_qa_pairs import (
    has_standalone_numbers,
    needs_generalizing,
    numbers_are_backed,
    rewrite_problems,
)


def _pair(**changes: Any) -> dict[str, Any]:
    pair = {
        "question": "How strong is slag mortar?", "scope": "paper_specific",
        "answer": "Strength was 42.5 MPa.",
        "evidence": ["Strength rose with slag."], "evidence_found": [True],
    }  # fmt: skip
    return pair | changes


def test_needs_generalizing_takes_on_topic_pairs_with_numbers_nothing_backs() -> None:
    assert needs_generalizing(_pair())
    japanese = ["転炉スラグの強度は材齢とともに増加し、膨張は水和により生じた"]
    assert needs_generalizing(_pair(answer="It rose.", evidence=japanese))
    assert needs_generalizing(_pair(scope="general"))  # a general answer with a number
    assert not needs_generalizing(_pair(scope="general", answer="It rises with curing."))
    assert not needs_generalizing(_pair(evidence=["It reached 42.5 MPa."]))
    assert not needs_generalizing(_pair(evidence_found=[False]))
    assert not needs_generalizing(_pair(question="How strong is fiber mortar?"))


def test_standalone_numbers_ignore_formula_digits() -> None:
    assert not has_standalone_numbers("C3S and Ca2SiO4 react with CO2; MgO turns into Mg(OH)2.")
    assert not has_standalone_numbers("Tested to EN 1744-1, ASTM D4792 and EPA Method 1311.")
    assert not has_standalone_numbers("Larnite (2CaO.SiO2) seen by 25Mg NMR.")
    assert has_standalone_numbers("It reached 42.5 MPa.")
    assert has_standalone_numbers("about 20% replacement")


def test_numbers_are_backed_ignores_formula_digits_and_decimal_commas() -> None:
    assert numbers_are_backed(_pair(answer="SO3 fell to 0.6% in C2S-rich slag.", evidence=["0,6%"]))
    assert not numbers_are_backed(_pair(answer="It took 45 days.", evidence=["It took weeks."]))


def test_rewrite_problems_catch_each_slip() -> None:
    original = {
        "question": "How did ageing change free lime in the EAF slag EAFS1?",
        "answer": "Free lime fell to 0% after 45 days.",
        "evidence": ["Ageing eliminated free lime."],
    }
    ok = "In EAF slag, wet-dry ageing can remove free lime; Fe2O3, C2S and Mg(OH)2 stay."

    assert rewrite_problems(original, "How does ageing affect EAF slag?", ok) == []
    assert rewrite_problems(original, "Q on EAF slag?", "It fell within 45 days.") == ["number"]
    assert rewrite_problems(original, "Q on steel slag?", "Ageing removes free lime.") == [
        "widened"
    ]
    assert rewrite_problems(original, "Q on EAF and BOF slag?", "It can fall.") == ["widened"]
    assert rewrite_problems(original, "Q on EAF slag?", "It typically falls.") == ["rule"]
    assert rewrite_problems(original, "Q on EAF slag EAFS1?", "It can fall.") == ["label"]
