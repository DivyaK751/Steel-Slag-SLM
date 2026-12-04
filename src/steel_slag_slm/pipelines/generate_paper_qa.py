"""Write fine-tuning question-answer pairs from parsed papers with Gemini, one file per paper.

Each paper's text, tables and figure readings come from its parsed.json in Drive. Several
papers are sent at once, and failed ones are retried in later rounds (gemini_batches). Each
finished paper is saved to <output_dir>/<paper_id>.json right away, so a rerun (or another
shard) skips papers already done with the same prompt version.
"""

import asyncio
import json
import logging
import re
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from google.adk.runners import Runner
from pydantic import BaseModel

from steel_slag_slm.agents.paper_qa_writer import evidence_found, normalize_passage, write_paper_qa
from steel_slag_slm.config import PaperQaSettings
from steel_slag_slm.data import drive_storage, parsed_index
from steel_slag_slm.data.paper_qa_pairs import numbers_are_backed
from steel_slag_slm.data.parsed_document import parse_parsed_json
from steel_slag_slm.llm.costs import estimate_cost_usd
from steel_slag_slm.llm.prompts import PromptTemplate
from steel_slag_slm.pipelines.gemini_batches import BatchState, run_in_rounds
from steel_slag_slm.rag.chunking import build_chunks, figure_texts
from steel_slag_slm.schemas import PaperQuestionSet, ParsedPaper

logger = logging.getLogger(__name__)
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
    numbers_unbacked: int = 0  # pairs whose answer has a number its evidence lacks
    scopes: Counter[str] = field(default_factory=Counter)
    angles: Counter[str] = field(default_factory=Counter)  # knowledge questions only
    spent_usd: float = 0.0
    stop_reason: str | None = None


@dataclass
class _Run:
    service: Any
    runner: Runner
    prompt: PromptTemplate
    settings: PaperQaSettings
    out_dir: Path
    titles: Mapping[str, str]
    state: BatchState
    schema: type[BaseModel]
    drive: asyncio.Lock = field(default_factory=asyncio.Lock)  # Drive client is not thread-safe
    report: PaperQaReport = field(default_factory=PaperQaReport)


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
    schema: type[BaseModel] = PaperQuestionSet,
    keep_paper: Callable[[str], bool] | None = None,
) -> PaperQaReport:
    """Write question-answer pairs for the parsed papers not done yet, or only paper_ids.

    shard (k, n) keeps every n-th paper starting at the k-th, so n processes can split the
    corpus. max_papers counts papers still to do, after the shard is taken. schema is the
    answer's shape the prompt asks for; any field besides "questions" (such as a paper's
    key facts) is saved beside them. keep_paper, if given, keeps only the paper IDs it
    accepts (e.g. the training split's), before max_papers is applied.

    Raises:
        ValueError: If a requested paper is not parsed in this folder.
    """
    index = parsed_index.load_index(service, parsed_folder_id, index_file_name)
    papers = select_papers(index, paper_ids, shard)
    if keep_paper is not None:
        papers = [paper for paper in papers if keep_paper(paper[0])]
    done = {paper_id for paper_id, _ in papers if is_done(out_dir / f"{paper_id}.json", prompt)}
    todo = [paper for paper in papers if paper[0] not in done][:max_papers]
    state = BatchState(max_run_usd)
    run = _Run(service, runner, prompt, settings, out_dir, titles or {}, state, schema)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Writing question-answer pairs for %d papers", len(todo))
    asyncio.run(
        run_in_rounds(
            state, todo, lambda paper: _write_paper(run, *paper), settings.max_concurrency,
            name=lambda paper: paper[0],
        )
    )  # fmt: skip
    run.report.outcomes = state.outcomes + Counter(already_done=len(done))
    run.report.spent_usd = state.spent_usd
    run.report.stop_reason = state.stop_reason
    return run.report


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
    if run.state.stop_reason is not None:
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
    await run.state.wait_if_failing()
    if run.state.stop_reason is not None:
        return "not_started"
    started = time.monotonic()
    try:
        answer = await write_paper_qa(
            run.runner, run.prompt, fields, run.settings.call_timeout_s, run.schema
        )
    except Exception as error:
        # Errors reaching Gemini (quota, outage, timeout) or bad answers: retried in a later round
        run.state.failed()
        usage = getattr(error, "usage", None)
        if usage is not None:
            run.state.spent_usd += estimate_cost_usd(usage, run.settings.prices)
        logger.warning("%s: %s: %s", paper_id, type(error).__name__, str(error)[:300])
        return "failed"
    run.state.succeeded()
    cost = estimate_cost_usd(answer.usage, run.settings.prices)
    run.state.spent_usd += cost

    source = normalize_passage(f"{text}\n{figures}")
    questions = []
    for question in answer.result.questions:
        found = evidence_found(question.evidence, source)
        run.report.evidence_missing += not (found and all(found))
        # A "calculate" answer computes a new number from the values it quotes
        if getattr(question, "angle", None) != "calculate":
            run.report.numbers_unbacked += not numbers_are_backed(question.model_dump())
        run.report.scopes[question.scope] += 1
        if angle := getattr(question, "angle", None):
            run.report.angles[angle] += 1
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
        **answer_extras(answer.result, source),
        "questions": questions,
    }
    path = run.out_dir / f"{paper_id}.json"
    partial = path.with_suffix(".json.tmp")  # renamed when complete, so no half-written file
    partial.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    partial.replace(path)
    logger.info("%s: %d pairs (%.0f s, $%.3f)", paper_id, len(questions), record["seconds"], cost)
    return "written" if questions else "no_questions"


def answer_extras(result: BaseModel, normalized_source: str) -> dict[str, Any]:
    """Return the answer's fields besides its questions; facts get their evidence checked."""
    fields = result.model_dump(exclude={"questions"})
    for fact in fields.get("facts", []):
        fact["evidence_found"] = evidence_found(fact["evidence"], normalized_source)
    return fields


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
    if report.questions:
        lines.append("  " + ", ".join(f"{count} {scope}" for scope, count in report.scopes.items()))
    if report.angles:
        lines.append("  " + ", ".join(f"{count} {angle}" for angle, count in report.angles.items()))
    if report.evidence_missing:
        lines.append(f"  {report.evidence_missing} with evidence not found verbatim in the paper")
    if report.numbers_unbacked:
        lines.append(
            f"  {report.numbers_unbacked} with a number in the answer but not the evidence"
        )
    lines.append(f"Gemini cost: about ${report.spent_usd:.2f}")
    if report.stop_reason is not None:
        lines.append(f"Stopped early: {report.stop_reason}; rerun to continue")
    return "\n".join(lines)
