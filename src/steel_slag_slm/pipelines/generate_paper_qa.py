"""Write fine-tuning question-answer pairs from parsed papers with Gemini, one file per paper.

Each paper's text, tables and figure readings come from its parsed.json in Drive. Several
papers are sent at once; each finished paper is saved to <output_dir>/<paper_id>.json right
away, so a rerun (or another shard) skips papers already done with the same prompt version.
"""

import asyncio
import json
import logging
import re
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from google.adk.runners import Runner

from steel_slag_slm.agents.paper_qa_writer import evidence_found, normalize_passage, write_paper_qa
from steel_slag_slm.agents.runner import gather_bounded
from steel_slag_slm.config import PaperQaSettings
from steel_slag_slm.data import drive_storage, parsed_index
from steel_slag_slm.data.parsed_document import parse_parsed_json
from steel_slag_slm.llm.costs import estimate_cost_usd
from steel_slag_slm.llm.prompts import PromptTemplate
from steel_slag_slm.rag.chunking import build_chunks, figure_texts
from steel_slag_slm.schemas import ParsedPaper

logger = logging.getLogger(__name__)
# Failed papers (API errors, timeouts, Drive errors) are tried again after the pass over all
# papers, waiting longer before each round, so a short outage or quota burst costs nothing
RETRY_ROUNDS = 3
RETRY_WAIT_S = 120  # before the first retry round; doubles each round
# This many papers failing in a row pauses every call for PAUSE_S, then calls resume
PAUSE_AFTER_FAILURES = 8
PAUSE_S = 120
# Pausing this many times without one success means Gemini is unusable (access revoked,
# credit spent): the run stops, and a rerun continues once that is fixed
MAX_PAUSES_IN_A_ROW = 5
# Sections left out of the text Gemini reads: they hold no findings to ask about
_SKIPPED_SECTIONS = re.compile(
    r"\b(?:references|bibliography|literature cited|acknowledge?ments?)\b", re.IGNORECASE
)
# The paper is read through the search index's chunking, so tables come with their
# descriptions; chunks this large keep each paragraph run and table whole
TEXT_CHUNK_CHARS = 4000
TABLE_CHUNK_CHARS = 20000
FIGURE_CHARS = 4000  # per figure reading


@dataclass
class PaperQaReport:
    """What a run did: paper outcomes, pairs written, estimated cost, and why it stopped."""

    outcomes: Counter[str] = field(default_factory=Counter)
    questions: int = 0
    evidence_missing: int = 0  # pairs with a passage the paper's text does not contain
    spent_usd: float = 0.0
    stop_reason: str | None = None


@dataclass
class _Run:
    service: Any
    runner: Runner
    prompt: PromptTemplate
    settings: PaperQaSettings
    out_dir: Path
    max_run_usd: float | None
    titles: Mapping[str, str]
    drive: asyncio.Lock = field(default_factory=asyncio.Lock)  # Drive client is not thread-safe
    pause: asyncio.Lock = field(default_factory=asyncio.Lock)  # one pause at a time
    report: PaperQaReport = field(default_factory=PaperQaReport)
    failure_streak: int = 0
    pauses_in_a_row: int = 0

    @property
    def stop_reason(self) -> str | None:
        """Why no more papers should be sent, or None while the run can go on."""
        if self.max_run_usd is not None and self.report.spent_usd >= self.max_run_usd:
            return f"reached the ${self.max_run_usd:.2f} Gemini budget for this run"
        if self.pauses_in_a_row >= MAX_PAUSES_IN_A_ROW:
            return "Gemini kept failing after several pauses; check access and credit"
        return None

    def failed(self) -> None:
        self.failure_streak += 1

    def succeeded(self) -> None:
        self.failure_streak = 0
        self.pauses_in_a_row = 0

    async def wait_if_failing(self) -> None:
        """Pause all calls for a while after many failures in a row, e.g. a quota burst."""
        async with self.pause:
            if self.failure_streak < PAUSE_AFTER_FAILURES or self.stop_reason is not None:
                return
            logger.warning("%d papers failed in a row; pausing %d s", self.failure_streak, PAUSE_S)
            await asyncio.sleep(PAUSE_S)
            self.failure_streak = 0
            self.pauses_in_a_row += 1


def run_paper_qa(
    service: Any,
    parsed_folder_id: str,
    index_file_name: str,
    runner: Runner,
    prompt: PromptTemplate,
    settings: PaperQaSettings,
    out_dir: Path,
    paper_ids: Sequence[str] | None = None,
    max_papers: int | None = None,
    shard: tuple[int, int] = (1, 1),
    max_run_usd: float | None = None,
    titles: Mapping[str, str] | None = None,
) -> PaperQaReport:
    """Write question-answer pairs for the parsed papers not done yet, or only paper_ids.

    shard (k, n) keeps every n-th paper starting at the k-th, so n processes can split the
    corpus. max_papers counts papers still to do, after the shard is taken.

    Raises:
        ValueError: If a requested paper is not parsed in this folder.
    """
    index = parsed_index.load_index(service, parsed_folder_id, index_file_name)
    papers = select_papers(index, paper_ids, shard)
    done = {paper_id for paper_id, _ in papers if is_done(out_dir / f"{paper_id}.json", prompt)}
    todo = [paper for paper in papers if paper[0] not in done][:max_papers]
    run = _Run(service, runner, prompt, settings, out_dir, max_run_usd, titles or {})
    run.report.outcomes["already_done"] = len(done)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Writing question-answer pairs for %d papers", len(todo))
    asyncio.run(_write_all(run, todo))
    run.report.stop_reason = run.stop_reason
    return run.report


async def _write_all(run: _Run, todo: list[tuple[str, Mapping[str, Any]]]) -> None:
    """Write every paper, then retry the failed ones in later rounds; count the outcomes."""
    pending = todo
    for round_number in range(RETRY_ROUNDS + 1):
        if round_number:
            wait_s = RETRY_WAIT_S * 2 ** (round_number - 1)
            logger.info(
                "Retry round %d of %d: %d papers, after %d s",
                round_number, RETRY_ROUNDS, len(pending), wait_s,
            )  # fmt: skip
            await asyncio.sleep(wait_s)
            run.failure_streak = 0
        results = await gather_bounded(
            pending, lambda paper: _write_paper(run, *paper), run.settings.max_concurrency
        )
        failed = []
        for paper, result in zip(pending, results, strict=True):
            if isinstance(result, Exception):
                # Unreadable parsed.json or a failed Drive call; Gemini errors are caught inside
                logger.warning("%s: %s: %s", paper[0], type(result).__name__, result)
                failed.append(paper)
            elif result == "failed":
                failed.append(paper)
            else:
                run.report.outcomes[result] += 1
        run.report.outcomes["retried"] += len(pending) if round_number else 0
        pending = failed
        if not pending or run.stop_reason is not None:
            break
    run.report.outcomes["failed"] += len(pending)


def select_papers(
    index: Mapping[str, Mapping[str, Any]],
    paper_ids: Sequence[str] | None,
    shard: tuple[int, int],
) -> list[tuple[str, Mapping[str, Any]]]:
    """Return the parsed papers in ID order, limited to paper_ids, then to the shard."""
    parsed = {
        paper_id: entry
        for paper_id, entry in index.items()
        if entry.get("status") != "skipped" and entry.get("json_file_id")
    }
    if paper_ids is not None:
        missing = sorted(set(paper_ids) - parsed.keys())
        if missing:
            raise ValueError(f"Not parsed in this folder: {', '.join(missing)}")
        parsed = {paper_id: parsed[paper_id] for paper_id in paper_ids}
    number, count = shard
    return sorted(parsed.items())[number - 1 :: count]


def is_done(path: Path, prompt: PromptTemplate) -> bool:
    """Return True if the paper's file exists and was written with this prompt version."""
    try:
        record = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return bool(
        record.get("prompt_name") == prompt.name and record.get("prompt_version") == prompt.version
    )


def paper_text(paper: ParsedPaper) -> str:
    """Return the paper's text and tables in reading order, as the search index reads them.

    Each table is led by its Gemini description when it has one. Figures are left out (see
    figures_text), and so are the reference list and acknowledgements.
    """
    parts: list[str] = []
    section = ""
    for chunk in build_chunks(paper, TEXT_CHUNK_CHARS, TABLE_CHUNK_CHARS):
        if chunk.kind == "figure" or _SKIPPED_SECTIONS.search(chunk.section):
            continue
        if chunk.section and chunk.section != section:
            parts.append(f"## {chunk.section}")
        section = chunk.section
        parts.append(chunk.text)
    return "\n\n".join(parts)


def figures_text(paper: ParsedPaper) -> str:
    """Return the paper's figure captions and readings as text, or "(none)"."""
    texts = ["\n".join(figure_texts(figure, FIGURE_CHARS)) for figure in paper.figures]
    return "\n\n".join(text for text in texts if text.strip()) or "(none)"


async def _write_paper(run: _Run, paper_id: str, entry: Mapping[str, Any]) -> str:
    """Write one paper's pairs to its file; return the paper's outcome."""
    if run.stop_reason is not None:
        return "not_started"
    async with run.drive:
        content = await asyncio.to_thread(
            drive_storage.download_file, run.service, entry["json_file_id"]
        )
    paper = parse_parsed_json(content)
    text = paper_text(paper)
    truncated = len(text) > run.settings.max_paper_chars
    text = text[: run.settings.max_paper_chars]
    figures = figures_text(paper)
    fields = {
        "paper_id": paper_id,
        "paper_title": run.titles.get(paper_id, "") or "(unknown)",
        "paper_text": text,
        "figures": figures,
        "max_questions": str(run.settings.max_questions),
    }
    await run.wait_if_failing()
    if run.stop_reason is not None:
        return "not_started"
    started = time.monotonic()
    try:
        answer = await write_paper_qa(run.runner, run.prompt, fields, run.settings.call_timeout_s)
    except Exception as error:
        # Errors reaching Gemini (quota, outage, timeout) or bad answers: retried in a later round
        run.failed()
        usage = getattr(error, "usage", None)
        if usage is not None:
            run.report.spent_usd += estimate_cost_usd(usage, run.settings.prices)
        logger.warning("%s: %s: %s", paper_id, type(error).__name__, str(error)[:300])
        return "failed"
    run.succeeded()
    cost = estimate_cost_usd(answer.usage, run.settings.prices)
    run.report.spent_usd += cost

    source = normalize_passage(f"{text}\n{figures}")
    questions = []
    for question in answer.result.questions:
        found = evidence_found(question.evidence, source)
        run.report.evidence_missing += not (found and all(found))
        questions.append({**question.model_dump(), "evidence_found": found})
    run.report.questions += len(questions)
    record = {
        "paper_id": paper_id,
        "title": fields["paper_title"],
        "prompt_name": run.prompt.name,
        "prompt_version": run.prompt.version,
        "model": run.settings.model,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "text_chars": len(text),
        "truncated": truncated,
        "seconds": round(time.monotonic() - started, 1),
        "cost_usd": round(cost, 4),
        "questions": questions,
    }
    path = run.out_dir / f"{paper_id}.json"
    partial = path.with_suffix(".json.tmp")  # renamed when complete, so no half-written file
    partial.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    partial.replace(path)
    logger.info("%s: %d pairs (%.0f s, $%.3f)", paper_id, len(questions), record["seconds"], cost)
    return "written" if questions else "no_questions"


_OUTCOMES = (
    ("written", "pairs written"),
    ("no_questions", "Gemini wrote no pairs"),
    ("already_done", "already done with this prompt version"),
    ("not_started", "not started (run stopped early)"),
    ("retried", "paper attempts in retry rounds"),
    ("failed", "still failed after every retry round (rerun to try again)"),
)


def format_paper_qa_summary(report: PaperQaReport, out_dir: Path) -> str:
    """Summarize a run for the terminal; zero counts are left out."""
    lines = [f"Question-answer pairs ({out_dir})", "Papers:"]
    lines += [
        f"  {report.outcomes[key]:>5}  {label}" for key, label in _OUTCOMES if report.outcomes[key]
    ]
    lines.append(f"Pairs written: {report.questions}")
    if report.evidence_missing:
        lines.append(f"  {report.evidence_missing} with evidence not found verbatim in the paper")
    lines.append(f"Gemini cost: about ${report.spent_usd:.2f}")
    if report.stop_reason is not None:
        lines.append(f"Stopped early: {report.stop_reason}; rerun to continue")
    return "\n".join(lines)
