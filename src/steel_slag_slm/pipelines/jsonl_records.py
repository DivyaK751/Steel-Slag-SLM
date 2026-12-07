"""Per-question records in one JSONL file per paper, built in parallel and resumable.

Used by the steps of the v2 fine-tuning data: a rerun skips the questions already written.
"""

import json
import logging
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

logger = logging.getLogger(__name__)
Item = TypeVar("Item")
_LOG_EVERY = 25


def done_ids(output_dir: Path) -> set[str]:
    """The IDs of the records already written to output_dir, so a rerun skips them."""
    return {record["id"] for record in read_records(output_dir)}


def read_records(output_dir: Path) -> list[dict[str, Any]]:
    """Every record written to output_dir so far (none if it doesn't exist).

    Hidden files are skipped: a tar made on a Mac adds "._W123.jsonl" metadata files.
    """
    return [
        json.loads(line)
        for path in sorted(output_dir.glob("*.jsonl"))
        if not path.name.startswith(".")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def remove_records(output_dir: Path, ids: set[str]) -> int:
    """Delete the records with these IDs from output_dir's files, so a rerun builds them
    again; returns how many were removed."""
    removed = 0
    for path in sorted(output_dir.glob("*.jsonl")):
        if path.name.startswith("."):
            continue
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line]
        kept = [line for line in lines if json.loads(line)["id"] not in ids]
        if len(kept) < len(lines):
            removed += len(lines) - len(kept)
            path.write_text("".join(f"{line}\n" for line in kept), encoding="utf-8")
    return removed


def write_records(
    items: Sequence[Item],
    build: Callable[[Item], dict[str, Any]],
    item_id: Callable[[Item], str],
    output_dir: Path,
    concurrency: int,
    over_budget: Callable[[], bool] = lambda: False,
) -> Counter[str]:
    """Build each item's record in parallel and append it to <output_dir>/<paper_id>.jsonl.

    An item whose build raises (model or search error), or comes up once over_budget() is
    true, is left out, so the next run does it. Returns how many records ended in each status.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    outcomes: Counter[str] = Counter()

    def build_one(item: Item) -> None:
        if over_budget():
            with lock:
                outcomes["over_budget"] += 1
            return
        try:
            record = build(item)
        except Exception:  # one failed item must not stop hours of work
            logger.exception("Failed on %s; a rerun retries it", item_id(item))
            record = {"status": "failed"}
        with lock:
            outcomes[record["status"]] += 1
            if record["status"] != "failed":
                path = output_dir / f"{record['paper_id']}.jsonl"
                with path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
            done = sum(outcomes.values())
            if done % _LOG_EVERY == 0 or done == len(items):
                logger.info("%d/%d done", done, len(items))

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(build_one, items))
    return outcomes
