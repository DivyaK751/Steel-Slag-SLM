"""Check a question reader's form and planned tools against the reader test set's expectations.

Each test question (configs/reader_eval.jsonl) has an `expect` dict. Its keys:
type (one message_type or a list), why (true: the answer needs reasoning, so not values-only),
my (about_my_slag), tools (exact tool list), tools_has (tools that must be among them),
props / props_after_ages (column name parts that must be asked for, before or after ages are
mapped to columns), no_props (parts that must not be), filters ({column: value or [op, value]})
and chem ({oxide: value}; {} means no chemistry).
"""

import ast
import re
from collections import Counter
from typing import Any

FILTER_OPS = {"=", "<", ">", "between", "contains"}


def _same_value(got: Any, want: Any) -> bool:
    """Text matches when either contains the other, ignoring case; numbers within 1e-6."""
    if isinstance(want, str):
        return isinstance(got, str) and (
            want.casefold() in got.casefold() or got.casefold() in want.casefold()
        )
    if isinstance(want, list):
        return (
            isinstance(got, list)
            and len(got) == len(want)
            and all(_same_value(g, w) for g, w in zip(got, want, strict=True))
        )
    try:
        return abs(float(got) - float(want)) < 1e-6
    except (TypeError, ValueError):
        return False


def _has_filter(filters: list[dict[str, Any]], column: str, want: Any) -> bool:
    """Whether a filter on column matches want: a value (=) or an [op, value] pair."""
    has_op = isinstance(want, list) and len(want) == 2 and want[0] in FILTER_OPS
    op, value = (want[0], want[1]) if has_op else ("=", want)
    ops = {"=", "contains"} if op == "=" else {op}
    return any(
        (f["column"] == column or f["column"].endswith("." + column))
        and f["op"] in ops
        and _same_value(f["value"], value)
        for f in filters
    )


def failed_checks(
    form: dict[str, Any] | None,
    tools: list[str],
    properties_after_ages: list[str],
    expect: dict[str, Any],
) -> list[str]:
    """The expectations a reading misses; empty when it passes. form None = no valid form."""
    if form is None:
        return ["no valid form"]
    failed = []
    if "type" in expect:
        allowed = expect["type"] if isinstance(expect["type"], list) else [expect["type"]]
        if form["message_type"] not in allowed:
            failed.append(f"type {form['message_type']} (want {'/'.join(allowed)})")
    if "why" in expect and form["values_only"] == expect["why"]:
        failed.append(f"values_only {form['values_only']} (want {not expect['why']})")
    if "my" in expect and form["about_my_slag"] != expect["my"]:
        failed.append(f"about_my_slag {form['about_my_slag']} (want {expect['my']})")
    if "tools" in expect and tools != expect["tools"]:
        failed.append(f"tools {tools} (want {expect['tools']})")
    if "tools_has" in expect and not set(expect["tools_has"]) <= set(tools):
        failed.append(f"tools {tools} (want to include {expect['tools_has']})")
    for key, properties in (
        ("props", form["properties"]),
        ("props_after_ages", properties_after_ages),
    ):
        for part in expect.get(key, []):
            if not any(part in p for p in properties):
                failed.append(f"{key} missing {part} (got {properties})")
    for part in expect.get("no_props", []):
        if any(part in p for p in form["properties"]):
            failed.append(f"properties should not have {part}")
    for column, want in expect.get("filters", {}).items():
        if not _has_filter(form["filters"], column, want):
            failed.append(f"filter {column} {want} missing (got {form['filters']})")
    if "chem" in expect:
        if expect["chem"] == {} and form["chemistry"]:
            failed.append(f"chemistry should be empty (got {form['chemistry']})")
        for oxide, value in expect["chem"].items():
            if not _same_value(form["chemistry"].get(oxide), value):
                failed.append(f"chemistry {oxide}={value} missing (got {form['chemistry']})")
    return failed


def is_extra_search_only(reason: str) -> bool:
    """Whether a failed tools check only added paper_search, which adds evidence and loses none."""
    found = re.match(r"tools (\[.*?\]) \(want (?:to include )?(\[.*?\])\)$", reason)
    if not found:
        return False
    got, want = (set(ast.literal_eval(part)) for part in found.groups())
    return want <= got and got - want <= {"paper_search"}


def summarise(records: list[dict[str, Any]]) -> str:
    """Passed count overall, counting an extra paper_search as harmless, and per category."""
    by_cat = Counter(r["cat"] for r in records)
    passed = Counter(r["cat"] for r in records if r["pass"])
    soft = sum(r["pass_soft"] for r in records)
    lines = [
        f"PASSED {sum(passed.values())}/{len(records)}",
        f"PASSED counting an extra paper_search as harmless: {soft}/{len(records)}",
        *(f"  {cat:<14} {passed[cat]}/{count}" for cat, count in by_cat.items()),
    ]
    seconds = [r["seconds"] for r in records[1:]]  # the first question also warms the model up
    if seconds:
        lines.append(f"{sum(seconds) / len(seconds):.1f} s per question after the first")
    return "\n".join(lines)
