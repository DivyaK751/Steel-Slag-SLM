from typing import Any

from steel_slag_slm.data.paper_qa_pairs import (
    has_standalone_numbers,
    numbers_are_backed,
)


def _pair(**changes: Any) -> dict[str, Any]:
    pair = {
        "scope": "paper_specific", "answer": "Strength was 42.5 MPa.",
        "evidence": ["Strength rose with slag."], "evidence_found": [True],
    }  # fmt: skip
    return pair | changes


def test_standalone_numbers_ignore_formula_digits() -> None:
    assert not has_standalone_numbers("C3S and Ca2SiO4 react with CO2; MgO turns into Mg(OH)2.")
    assert has_standalone_numbers("It reached 42.5 MPa.")
    assert has_standalone_numbers("about 20% replacement")


def test_numbers_are_backed_ignores_formula_digits_and_decimal_commas() -> None:
    assert numbers_are_backed(_pair(answer="SO3 fell to 0.6% in C2S-rich slag.", evidence=["0,6%"]))
    assert not numbers_are_backed(_pair(answer="It took 45 days.", evidence=["It took weeks."]))
