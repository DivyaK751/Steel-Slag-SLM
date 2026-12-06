"""Step A of the v2 fine-tuning data, for tables: questions that one paper's extracted values
answer, so the model learns to read [S#] rows and cite them with author and year.

Training papers with result rows are taken in a fixed pseudo-random order (a hash of the ID).
A question is kept only if every number it lists is in the paper's table text. Files have the
layout of generate-paper-qa --knowledge, so step B reads them the same way.
"""

import hashlib
import json
import logging
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from steel_slag_slm.agents.table_question_writer import TABLE_ANGLES, key_quote
from steel_slag_slm.pipelines.build_sft_evidence import holds
from steel_slag_slm.rag.slag_lookup import SlagLookup, render_evidence

logger = logging.getLogger(__name__)


def paper_order(paper_ids: Sequence[str]) -> list[str]:
    """The papers in a fixed pseudo-random order, so a cap on papers still spreads them."""
    return sorted(paper_ids, key=lambda paper: hashlib.sha256(paper.encode()).hexdigest())


def has_results(lookup: SlagLookup) -> bool:
    """Whether any slag has result rows (sheets 03-08), not only its chemistry."""
    return any(slag.rows_by_sheet for slag in lookup.slags)


def paper_tables(lookup: SlagLookup, max_chars: int) -> str:
    """The paper's table text as the chat renders it, cut at a line to at most max_chars."""
    text = render_evidence(lookup)
    if len(text) <= max_chars:
        return text
    return text[: text.rfind("\n", 0, max_chars)]


def checked_questions(questions: Sequence[dict[str, Any]], tables: str) -> list[dict[str, Any]]:
    """The questions whose numbers are all in the tables, as step B's question items."""
    kept = []
    for question in questions:
        key = key_quote(question["values"])
        if question.get("angle") in TABLE_ANGLES and holds(key, tables):
            kept.append(
                {
                    "question": question["question"].strip(),
                    "angle": question["angle"],
                    "scope": "general",
                    "evidence": [key],
                }
            )
    return kept


def _write_paper(path: Path, paper_id: str, questions: list[dict[str, Any]], **extra: Any) -> None:
    paper = {"paper_id": paper_id, "created_at": datetime.now(UTC).isoformat(), **extra}
    path.write_text(json.dumps(paper | {"questions": questions}, indent=1), encoding="utf-8")


def run_table_qa(
    papers: Sequence[str],
    lookup_paper: Callable[[str], SlagLookup],
    ask: Callable[[str], list[dict[str, Any]]],
    output_dir: Path,
    max_papers: int,
    max_table_chars: int,
    over_budget: Callable[[], bool] = lambda: False,
) -> Counter[str]:
    """Write <output_dir>/<paper_id>.json for up to max_papers papers not done yet.

    ask(tables) gives Gemini's questions. A paper without result rows is written with no
    questions, so later runs skip it; a paper that fails is left for the next run.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    outcomes: Counter[str] = Counter()
    for paper in papers:
        path = output_dir / f"{paper}.json"
        if path.exists():
            continue
        if outcomes["written"] >= max_papers or over_budget():
            break
        try:
            lookup = lookup_paper(paper)
            if not has_results(lookup):
                _write_paper(path, paper, [], skipped="no result rows")
                outcomes["no result rows"] += 1
                continue
            tables = paper_tables(lookup, max_table_chars)
            asked = ask(tables)
            kept = checked_questions(asked, tables)
        except Exception:
            logger.exception("Paper %s failed; the next run retries it", paper)
            outcomes["failed"] += 1
            continue
        _write_paper(path, paper, kept, rejected=len(asked) - len(kept))
        outcomes["written"] += 1
        outcomes["questions"] += len(kept)
        outcomes["rejected"] += len(asked) - len(kept)
    return outcomes


def summarize_table_qa(output_dir: Path) -> list[str]:
    """Report lines: papers with questions, and questions by angle."""
    papers = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(output_dir.glob("*.json"))]
    angles = Counter(q["angle"] for paper in papers for q in paper["questions"])
    with_questions = sum(bool(paper["questions"]) for paper in papers)
    return [
        f"{len(papers)} papers looked at, {with_questions} with questions: "
        f"{sum(angles.values())} questions",
        "  " + ", ".join(f"{angle} {n}" for angle, n in sorted(angles.items())),
    ]
