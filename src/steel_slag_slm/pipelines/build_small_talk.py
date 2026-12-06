"""Small-talk and off-topic examples for the v2 fine-tuning data.

Gemini writes the messages once (messages.json, reused by later runs), then replies to each
with the fine-tuned model's own prompt and the evidence the chat gives such a message: only
its reply instruction. A reply that breaks the prompt's small-talk rule is kept as
"dropped", so the run can report why.
"""

import json
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from steel_slag_slm.agents.evidence_package import reply_evidence
from steel_slag_slm.agents.small_talk_writer import reply_problems
from steel_slag_slm.pipelines.jsonl_records import write_records

PAPER_ID = "small_talk"  # the records' file name: they belong to no paper


def stored_messages(path: Path, write: Callable[[], list[dict[str, str]]]) -> list[dict[str, str]]:
    """The messages saved at path, or new ones from write(), saved there first."""
    if path.exists():
        messages: list[dict[str, str]] = json.loads(path.read_text(encoding="utf-8"))
        return messages
    messages = write()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(messages, indent=1, ensure_ascii=False), encoding="utf-8")
    return messages


def with_ids(messages: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    """Each message with a stable ID, "<kind>-<n>" in file order."""
    counts: Counter[str] = Counter()
    numbered = []
    for message in messages:
        numbered.append(message | {"id": f"{message['kind']}-{counts[message['kind']]}"})
        counts[message["kind"]] += 1
    return numbered


def reply_record(message: dict[str, str], reply: Callable[[str, str], str]) -> dict[str, Any]:
    """The example for one message: its evidence, the reply, and whether the reply is kept."""
    evidence = reply_evidence(message["text"], message["kind"])
    answer = reply(message["text"], evidence)
    problems = reply_problems(answer)
    return {
        "id": message["id"],
        "paper_id": PAPER_ID,
        "question": message["text"],
        "kind": message["kind"],
        "evidence": evidence,
        "answer": answer,
        "status": "dropped" if problems else "kept",
        "problems": problems,
    }


def run_small_talk(
    messages: Sequence[dict[str, str]],
    reply: Callable[[str, str], str],
    output_dir: Path,
    concurrency: int,
    over_budget: Callable[[], bool] = lambda: False,
) -> Counter[str]:
    """Reply to each message not done yet, appending to <output_dir>/small_talk.jsonl."""
    return write_records(
        messages,
        lambda message: reply_record(message, reply),
        lambda message: message["id"],
        output_dir,
        concurrency,
        over_budget,
    )
