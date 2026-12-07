from pathlib import Path
from typing import Any

from steel_slag_slm.pipelines.jsonl_records import (
    done_ids,
    read_records,
    remove_records,
    write_records,
)


def _build(item: str) -> dict[str, Any]:
    if item == "bad":
        raise RuntimeError("model error")
    return {"id": item, "paper_id": item[0], "status": "ok"}


def test_records_are_written_per_paper_and_failures_left_for_the_next_run(tmp_path: Path) -> None:
    outcomes = write_records(["a1", "a2", "b1", "bad"], _build, str, tmp_path, concurrency=2)

    assert outcomes == {"ok": 3, "failed": 1}
    assert sorted(path.name for path in tmp_path.glob("*.jsonl")) == ["a.jsonl", "b.jsonl"]
    assert done_ids(tmp_path) == {"a1", "a2", "b1"}


def test_nothing_is_built_once_over_budget(tmp_path: Path) -> None:
    outcomes = write_records(["a1"], _build, str, tmp_path, 1, over_budget=lambda: True)

    assert outcomes == {"over_budget": 1}
    assert read_records(tmp_path) == []


def test_a_missing_folder_has_no_records(tmp_path: Path) -> None:
    assert done_ids(tmp_path / "none") == set()


def test_removed_records_are_gone_and_the_others_kept(tmp_path: Path) -> None:
    (tmp_path / "W1.jsonl").write_text('{"id": "a"}\n{"id": "b"}\n', encoding="utf-8")
    (tmp_path / "W2.jsonl").write_text('{"id": "c"}\n', encoding="utf-8")

    assert remove_records(tmp_path, {"b", "x"}) == 1
    assert done_ids(tmp_path) == {"a", "c"}


def test_mac_metadata_files_are_skipped(tmp_path: Path) -> None:
    (tmp_path / "W1.jsonl").write_text('{"id": "a"}\n', encoding="utf-8")
    (tmp_path / "._W1.jsonl").write_bytes(b"\x00\x05\x16\x07\xa3 not utf-8")

    assert done_ids(tmp_path) == {"a"}
