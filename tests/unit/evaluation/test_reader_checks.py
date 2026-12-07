from steel_slag_slm.evaluation.reader_checks import failed_checks, is_extra_search_only, summarise

FORM = {
    "message_type": "question",
    "values_only": True,
    "about_my_slag": False,
    "properties": ["concrete_performance.compressive_strength_28d_mpa"],
    "filters": [
        {"column": "concrete_performance.steel_slag_type", "op": "=", "value": "BOF"},
        {"column": "concrete_performance.scm_replacement_pct", "op": "=", "value": 20.0},
    ],
    "chemistry": {},
}


def test_passing_form_has_no_failures() -> None:
    expect = {
        "type": "question",
        "why": False,
        "tools": ["lookup"],
        "props": ["compressive_strength_28d"],
        "filters": {"steel_slag_type": "bof", "scm_replacement_pct": 20},
        "chem": {},
    }
    assert failed_checks(FORM, ["lookup"], FORM["properties"], expect) == []


def test_wrong_operator_and_tools_fail() -> None:
    expect = {"tools": ["lookup"], "filters": {"scm_replacement_pct": [">", 20]}}
    failed = failed_checks(FORM, ["lookup", "paper_search"], [], expect)
    assert len(failed) == 2
    assert failed[0].startswith("tools")


def test_no_form_fails() -> None:
    assert failed_checks(None, ["paper_search"], [], {"type": "chat"}) == ["no valid form"]


def test_extra_paper_search_is_soft() -> None:
    assert is_extra_search_only("tools ['lookup', 'paper_search'] (want ['lookup'])")
    assert not is_extra_search_only("tools ['paper_search'] (want ['lookup'])")


def test_summary_counts_by_category() -> None:
    records = [
        {"cat": "chat", "pass": True, "pass_soft": True, "seconds": 5.0},
        {"cat": "chat", "pass": False, "pass_soft": True, "seconds": 3.0},
    ]
    summary = summarise(records)
    assert "PASSED 1/2" in summary
    assert "harmless: 2/2" in summary
    assert "3.0 s per question" in summary
