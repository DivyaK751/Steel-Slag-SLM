from typing import Any

from steel_slag_slm.data.paper_qa_pairs import has_standalone_numbers, needs_generalizing


def _pair(**changes: Any) -> dict[str, Any]:
    pair = {
        "scope": "paper_specific", "answer": "Strength was 42.5 MPa.",
        "evidence": ["Strength rose with slag."], "evidence_found": [True],
    }  # fmt: skip
    return pair | changes


def test_needs_generalizing_only_real_pairs_its_evidence_cant_back() -> None:
    assert needs_generalizing(_pair())
    assert needs_generalizing(
        _pair(
            answer="It rose.",
            evidence=["転炉スラグの強度は材齢とともに増加し、膨張は水和により生じた"],
        )
    )
    assert not needs_generalizing(_pair(evidence=["It reached 42.5 MPa."]))
    assert not needs_generalizing(_pair(scope="general"))
    assert not needs_generalizing(_pair(evidence_found=[False]))


def test_standalone_numbers_ignore_formula_digits() -> None:
    assert not has_standalone_numbers("C3S and Ca2SiO4 react with CO2; MgO turns into Mg(OH)2.")
    assert has_standalone_numbers("It reached 42.5 MPa.")
    assert has_standalone_numbers("about 20% replacement")
