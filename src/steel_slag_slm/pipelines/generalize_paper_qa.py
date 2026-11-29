"""Rewrite paper-specific Q&A pairs as general knowledge with Gemini, one file per paper.

The pairs come from generate-paper-qa's local files; only those whose evidence can't back
their answer are sent (data/paper_qa_pairs.needs_generalizing), all of a paper's in one
call. Each paper's rewrites are saved to <output_dir>/<paper_id>.json right away, so a
rerun skips papers already done with the same prompt version.
"""

import asyncio
import json
import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from google.adk.runners import Runner

from steel_slag_slm.agents.paper_qa_writer import generalize_paper_qa
from steel_slag_slm.config import PaperQaGeneralSettings
from steel_slag_slm.data.paper_qa_pairs import needs_generalizing, rewrite_problems
from steel_slag_slm.llm.costs import estimate_cost_usd
from steel_slag_slm.llm.prompts import PromptTemplate
from steel_slag_slm.pipelines.gemini_batches import BatchState, run_in_rounds
from steel_slag_slm.pipelines.generate_paper_qa import is_done

logger = logging.getLogger(__name__)
PaperJob = tuple[dict[str, Any], list[tuple[int, dict[str, Any]]]]  # paper, (index, pair)s


@dataclass
class GeneralizeReport:
    """What a run did: paper outcomes, pairs sent and kept, cost, and why it stopped."""

    outcomes: Counter[str] = field(default_factory=Counter)
    pairs_sent: int = 0
    pairs_kept: int = 0
    # Slips found in kept rewrites ("number", "widened"...); the dataset leaves them out
    problems: Counter[str] = field(default_factory=Counter)
    with_problems: int = 0
    spent_usd: float = 0.0
    stop_reason: str | None = None


@dataclass
class _Run:
    runner: Runner
    prompt: PromptTemplate
    settings: PaperQaGeneralSettings
    out_dir: Path
    state: BatchState
    report: GeneralizeReport = field(default_factory=GeneralizeReport)


def papers_to_generalize(qa_dir: Path, paper_ids: Sequence[str] | None = None) -> list[PaperJob]:
    """Return each paper with the pairs it needs rewritten, in ID order; papers with none
    are left out.

    Raises:
        ValueError: If a requested paper has no Q&A file.
    """
    paths = {path.stem: path for path in sorted(qa_dir.glob("W*.json"))}
    if paper_ids is not None:
        missing = sorted(set(paper_ids) - paths.keys())
        if missing:
            raise ValueError(f"No Q&A file for: {', '.join(missing)}")
        paths = {paper_id: paths[paper_id] for paper_id in sorted(paper_ids)}
    jobs = []
    for path in paths.values():
        paper = json.loads(path.read_text())
        pairs = [(i, pair) for i, pair in enumerate(paper["questions"]) if needs_generalizing(pair)]
        if pairs:
            jobs.append((paper, pairs))
    return jobs


def run_generalize_paper_qa(
    runner: Runner,
    prompt: PromptTemplate,
    settings: PaperQaGeneralSettings,
    out_dir: Path,
    paper_ids: Sequence[str] | None = None,
    max_papers: int | None = None,
    max_run_usd: float | None = None,
) -> GeneralizeReport:
    """Rewrite the pairs of every paper not done yet (or only paper_ids)."""
    jobs = papers_to_generalize(settings.qa_dir, paper_ids)
    done = {paper["paper_id"] for paper, _ in jobs if is_done(_path(out_dir, paper), prompt)}
    todo = [job for job in jobs if job[0]["paper_id"] not in done][:max_papers]
    state = BatchState(max_run_usd)
    run = _Run(runner, prompt, settings, out_dir, state)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Rewriting the pairs of %d papers", len(todo))
    asyncio.run(
        run_in_rounds(
            state, todo, lambda job: _generalize_paper(run, *job), settings.max_concurrency,
            name=lambda job: job[0]["paper_id"],
        )
    )  # fmt: skip
    run.report.outcomes = state.outcomes + Counter(already_done=len(done))
    run.report.spent_usd = state.spent_usd
    run.report.stop_reason = state.stop_reason
    return run.report


def _path(out_dir: Path, paper: dict[str, Any]) -> Path:
    return out_dir / f"{paper['paper_id']}.json"


async def _generalize_paper(
    run: _Run, paper: dict[str, Any], pairs: list[tuple[int, dict[str, Any]]]
) -> str:
    """Rewrite one paper's pairs and save them; return the paper's outcome."""
    await run.state.wait_if_failing()
    if run.state.stop_reason is not None:
        return "not_started"
    sent = [
        {key: pair[key] for key in ("type", "question", "answer", "evidence")} | {"index": index}
        for index, pair in pairs
    ]
    fields = {
        "paper_title": paper["title"] or "(unknown)",
        "pairs": json.dumps(sent, ensure_ascii=False, indent=1),
    }
    try:
        answer = await generalize_paper_qa(
            run.runner, run.prompt, fields, run.settings.call_timeout_s
        )
    except Exception as error:
        # Errors reaching Gemini (quota, outage, timeout) or bad answers: retried in a later round
        run.state.failed()
        usage = getattr(error, "usage", None)
        if usage is not None:
            run.state.spent_usd += estimate_cost_usd(usage, run.settings.prices)
        logger.warning("%s: %s: %s", paper["paper_id"], type(error).__name__, str(error)[:300])
        return "failed"
    run.state.succeeded()
    cost = estimate_cost_usd(answer.usage, run.settings.prices)
    run.state.spent_usd += cost

    rewrites = rewrites_to_keep(answer.result.model_dump()["pairs"], dict(pairs))
    run.report.pairs_sent += len(pairs)
    run.report.pairs_kept += len(rewrites)
    for rewrite in rewrites:
        run.report.problems.update(rewrite["problems"])
        run.report.with_problems += bool(rewrite["problems"])
    record = {
        "paper_id": paper["paper_id"],
        "title": paper["title"],
        "prompt_name": run.prompt.name,
        "prompt_version": run.prompt.version,
        "model": run.settings.model,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "cost_usd": round(cost, 4),
        "pairs_sent": len(pairs),
        "pairs": rewrites,
    }
    path = _path(run.out_dir, paper)
    partial = path.with_suffix(".json.tmp")  # renamed when complete, so no half-written file
    partial.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    partial.replace(path)
    logger.info("%s: kept %d of %d pairs", paper["paper_id"], len(rewrites), len(pairs))
    return "written"


def rewrites_to_keep(
    rewrites: list[dict[str, Any]], sources: dict[int, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Return the rewrites Gemini kept, with their source pair's labels.

    A rewrite for an index that wasn't sent, or with an empty question or answer, is dropped.
    """
    kept = []
    for rewrite in rewrites:
        source = sources.get(rewrite["index"])
        question, answer = rewrite["question"].strip(), rewrite["answer"].strip()
        if source is None or not rewrite["keep"] or not question or not answer:
            continue
        kept.append({
            "source_index": rewrite["index"], "question": question, "answer": answer,
            "type": source["type"], "difficulty": source["difficulty"], "style": source["style"],
            "problems": rewrite_problems(source, question, answer),
        })  # fmt: skip
    return kept


_OUTCOMES = (
    ("written", "rewritten"),
    ("already_done", "already done with this prompt version"),
    ("not_started", "not started (run stopped early)"),
    ("retried", "paper attempts in retry rounds"),
    ("failed", "still failed after every retry round (rerun to try again)"),
)


def format_generalize_summary(report: GeneralizeReport, out_dir: Path) -> str:
    """Summarize a run for the terminal; zero counts are left out."""
    lines = [f"General rewrites of paper-specific pairs ({out_dir})", "Papers:"]
    lines += [
        f"  {report.outcomes[key]:>5}  {label}" for key, label in _OUTCOMES if report.outcomes[key]
    ]
    lines.append(f"Pairs: {report.pairs_kept} kept of {report.pairs_sent} sent")
    if report.with_problems:
        found = ", ".join(f"{count} {name}" for name, count in report.problems.most_common())
        lines.append(
            f"  {report.with_problems} kept rewrites have a slip ({found}); left out later"
        )
    lines.append(f"Gemini cost: about ${report.spent_usd:.2f}")
    if report.stop_reason is not None:
        lines.append(f"Stopped early: {report.stop_reason}; rerun to continue")
    return "\n".join(lines)
