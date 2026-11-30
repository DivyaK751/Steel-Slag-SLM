from steel_slag_slm.pipelines.compare_sft import (
    CompareSftReport,
    format_compare_summary,
    pick_questions,
)


def test_pick_questions_draws_each_kind_up_to_its_count_reproducibly() -> None:
    examples = [{"id": f"g{i}", "kind": "grounded"} for i in range(10)] + [
        {"id": "r0", "kind": "refusal"}
    ]

    picked = pick_questions(examples, {"grounded": 3, "refusal": 5}, seed=1)

    assert [ex["kind"] for ex in picked] == ["grounded"] * 3 + ["refusal"]
    assert picked == pick_questions(examples, {"grounded": 3, "refusal": 5}, seed=1)


def test_summary_counts_checks_per_kind_and_model(tmp_path) -> None:
    row = {
        "kind": "refusal", "base": "Slag is useful.",
        "finetuned": "The sources do not answer this.",
        "checks": {"base": {"refused": False}, "finetuned": {"refused": True}},
    }  # fmt: skip

    summary = format_compare_summary(CompareSftReport(rows=[row]), tmp_path)

    assert "base      refused 0/1" in summary
    assert "finetuned refused 1/1" in summary
