"""Write reranker training questions from the search index's chunks, with Gemini.

Questions come only from papers outside the retrieval test corpora, so test scores stay
honest. Each paper lands wholly in train or dev, by a hash of its ID. A question is kept
only when it passes the test sets' own check: its answer is printed in the passage as a
whole value, and the question does not give the answer away. Questions are saved to Drive
after every batch of papers, and a rerun skips the papers already in the file.
"""

import asyncio
import hashlib
import json
import logging
import random
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from google.adk.runners import Runner

from steel_slag_slm.agents.question_writer import PassageToAsk, WrittenQuestion, write_question
from steel_slag_slm.agents.runner import gather_bounded
from steel_slag_slm.config import RerankerTrainingSettings
from steel_slag_slm.data import drive_storage
from steel_slag_slm.evaluation.retrieval_metrics import contains_value
from steel_slag_slm.llm.costs import estimate_cost_usd
from steel_slag_slm.llm.prompts import PromptTemplate
from steel_slag_slm.pipelines.run_summary import count_lines
from steel_slag_slm.rag.chunking import passage_for_reranking, text_without_description
from steel_slag_slm.schemas import Chunk, ChunkKind, SearchQuestion

logger = logging.getLogger(__name__)
# Questions are saved to Drive after each batch, so a stopped run loses little work
PAPERS_PER_BATCH = 8
Split = Literal["train", "dev"]


@dataclass(frozen=True, slots=True)
class TrainingQuestion:
    """A checked question, the chunk that answers it, and the split of its paper."""

    paper_id: str
    position: int  # the chunk's position in its paper, in the index it was drawn from
    kind: ChunkKind
    split: Split
    query: str
    answer: str
    passage: str  # what the reranker reads for the chunk: title, section, text
    prompt_version: int


@dataclass
class QuestionWritingReport:
    """Every saved question, what happened to each paper and passage, and the cost."""

    questions: list[TrainingQuestion] = field(default_factory=list)
    outcomes: Counter[str] = field(default_factory=Counter)
    spent_usd: float = 0.0
    stop_reason: str | None = None


def read_corpus_ids(corpus_files: Sequence[Path]) -> set[str]:
    """Return the paper IDs the corpus files list, one or more per line."""
    return {paper_id for path in corpus_files for paper_id in path.read_text().split()}


def paper_split(paper_id: str, dev_share: float, seed: int) -> Split:
    """Put a paper in dev or train by a hash of its ID; the same for every run and order."""
    digest = hashlib.sha256(f"{seed}:{paper_id}".encode()).digest()
    return "dev" if int.from_bytes(digest[:8], "big") / 2**64 < dev_share else "train"


def pick_passages(
    chunks: Sequence[Chunk], per_kind: Mapping[ChunkKind, int], min_chars: int, seed: int
) -> list[Chunk]:
    """Pick up to per_kind[kind] chunks of one paper at random, in reading order.

    Only chunks whose own text (without a table description) has min_chars count. The
    pick depends on the seed and the paper alone, so a rerun asks about the same chunks.
    """
    if not chunks:
        return []
    rng = random.Random(f"{seed}:{chunks[0].paper_id}")
    picked: list[Chunk] = []
    for kind, count in sorted(per_kind.items()):
        pool = [
            c for c in chunks if c.kind == kind and len(text_without_description(c)) >= min_chars
        ]
        picked += rng.sample(pool, min(count, len(pool)))
    return sorted(picked, key=lambda chunk: chunk.position)


def check_question(written: WrittenQuestion, passage: str) -> str:
    """Return "written" for a question to keep, or why it is dropped."""
    if written.question is None:
        return "no_answer"
    query, answer = written.question.question.strip(), written.question.answer.strip()
    if not query or not answer:
        return "nothing_to_ask"
    # Strict: an answer of "45" where the passage prints "45.2" is a cut-off value
    if not contains_value(passage, answer, strict=True):
        return "answer_not_in_passage"
    if contains_value(query, answer):
        return "answer_in_question"
    return "written"


def questions_to_jsonl(questions: Sequence[TrainingQuestion]) -> str:
    """One JSON object per line, in the order given."""
    return "".join(
        json.dumps(asdict(question), ensure_ascii=False) + "\n" for question in questions
    )


def questions_from_jsonl(text: str) -> list[TrainingQuestion]:
    """Read questions written by questions_to_jsonl; blank text gives none."""
    return [TrainingQuestion(**json.loads(line)) for line in text.splitlines() if line.strip()]


def run_question_writing(
    service: Any,
    folder_id: str,
    chunks: Sequence[Chunk],
    runner: Runner,
    prompt: PromptTemplate,
    settings: RerankerTrainingSettings,
    max_papers: int | None = None,
    max_run_usd: float | None = None,
    max_seconds: float | None = None,
) -> QuestionWritingReport:
    """Write questions for the papers of chunks not yet in folder_id's questions file.

    Stops starting new batches once max_run_usd is spent, max_seconds have passed, or every
    Gemini call of a batch failed. A paper that gave no question is tried again next run.

    Raises:
        ValueError: If max_papers is not positive.
    """
    if max_papers is not None and max_papers <= 0:
        raise ValueError("max_papers must be greater than zero")
    report = QuestionWritingReport()
    report.questions = questions_from_jsonl(
        drive_storage.read_text_file(service, folder_id, settings.questions_file_name)
    )
    papers = _papers_to_ask(chunks, settings, {q.paper_id for q in report.questions}, report)
    papers = papers[:max_papers]
    deadline = time.monotonic() + max_seconds if max_seconds is not None else None
    for start in range(0, len(papers), PAPERS_PER_BATCH):
        report.stop_reason = _stop_reason(report, max_run_usd, deadline)
        if report.stop_reason:
            break
        batch = papers[start : start + PAPERS_PER_BATCH]
        asyncio.run(_ask_batch(batch, runner, prompt, settings, report))
        drive_storage.write_text_file(
            service, folder_id, settings.questions_file_name, questions_to_jsonl(report.questions)
        )
        logger.info(
            "%d papers asked, %d questions saved, $%.2f spent",
            report.outcomes["papers_asked"], len(report.questions), report.spent_usd,
        )  # fmt: skip
    return report


def _papers_to_ask(
    chunks: Sequence[Chunk],
    settings: RerankerTrainingSettings,
    done: set[str],
    report: QuestionWritingReport,
) -> list[list[Chunk]]:
    """Group chunks by paper, leaving out test papers, papers done and untitled papers."""
    by_paper: defaultdict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        by_paper[chunk.paper_id].append(chunk)
    test_papers = read_corpus_ids(settings.excluded_corpora)
    papers: list[list[Chunk]] = []
    for paper_id in sorted(by_paper):
        if paper_id in test_papers:
            report.outcomes["papers_in_test_corpora"] += 1
        elif paper_id in done:
            report.outcomes["papers_already_done"] += 1
        elif not by_paper[paper_id][0].paper_title:
            # Questions name the study by its title; without one they could fit any paper
            report.outcomes["papers_without_title"] += 1
        else:
            papers.append(by_paper[paper_id])
    return papers


def _stop_reason(
    report: QuestionWritingReport, max_run_usd: float | None, deadline: float | None
) -> str | None:
    if max_run_usd is not None and report.spent_usd >= max_run_usd:
        return f"reached the ${max_run_usd:.2f} Gemini budget for this run"
    if deadline is not None and time.monotonic() >= deadline:
        return "reached the time limit for this run"
    if report.outcomes["batch_all_failed"]:
        return "every Gemini call of a batch failed; check Gemini access"
    return None


async def _ask_batch(
    papers: Sequence[Sequence[Chunk]],
    runner: Runner,
    prompt: PromptTemplate,
    settings: RerankerTrainingSettings,
    report: QuestionWritingReport,
) -> None:
    """Ask about the picked passages of a batch of papers and keep the questions that pass."""
    picked = [
        chunk
        for paper in papers
        for chunk in pick_passages(
            paper, settings.questions_per_paper, settings.min_passage_chars, settings.seed
        )
    ]

    async def ask(chunk: Chunk) -> WrittenQuestion:
        passage = PassageToAsk(
            chunk.paper_title, chunk.section, chunk.kind, text_without_description(chunk)
        )
        return await write_question(runner, prompt, passage, settings.call_timeout_s)

    results = await gather_bounded(picked, ask, settings.max_concurrency)
    report.outcomes["papers_asked"] += len(papers)
    for chunk, result in zip(picked, results, strict=True):
        if isinstance(result, Exception):
            logger.warning("Could not ask about %s #%d: %s", chunk.paper_id, chunk.position, result)
            report.outcomes["failed"] += 1
            continue
        report.spent_usd += estimate_cost_usd(result.usage, settings.prices)
        outcome = check_question(result, text_without_description(chunk))
        report.outcomes[outcome] += 1
        if outcome == "written" and result.question is not None:
            report.questions.append(_training_question(chunk, result.question, settings, prompt))
    if picked and all(isinstance(result, Exception) for result in results):
        report.outcomes["batch_all_failed"] += 1


def _training_question(
    chunk: Chunk,
    question: SearchQuestion,
    settings: RerankerTrainingSettings,
    prompt: PromptTemplate,
) -> TrainingQuestion:
    return TrainingQuestion(
        paper_id=chunk.paper_id,
        position=chunk.position,
        kind=chunk.kind,
        split=paper_split(chunk.paper_id, settings.dev_share, settings.seed),
        query=question.question.strip(),
        answer=question.answer.strip(),
        passage=passage_for_reranking(chunk),
        prompt_version=prompt.version,
    )


_PAPER_OUTCOMES = (
    ("papers_asked", "asked in this run"),
    ("papers_already_done", "already have questions"),
    ("papers_in_test_corpora", "in a retrieval test corpus, never used"),
    ("papers_without_title", "skipped: no title in the index"),
)
_PASSAGE_OUTCOMES = (
    ("written", "question kept"),
    ("nothing_to_ask", "nothing worth asking"),
    ("answer_not_in_passage", "dropped: answer not printed in the passage"),
    ("answer_in_question", "dropped: question gives the answer away"),
    ("no_answer", "dropped: malformed or late Gemini answer"),
    ("failed", "failed: Gemini error"),
)


def format_question_summary(report: QuestionWritingReport, chunks: Sequence[Chunk]) -> str:
    """Summarize a run for the terminal and the Actions page; zero counts are left out."""
    tables = [chunk for chunk in chunks if chunk.kind == "table"]
    described = sum(1 for chunk in tables if chunk.description_lines)
    splits = Counter(question.split for question in report.questions)
    kinds = Counter(question.kind for question in report.questions)
    lines = [
        "Reranker training questions",
        f"  {len(report.questions)} saved: train {splits['train']}, dev {splits['dev']}; "
        f"table {kinds['table']}, figure {kinds['figure']}, text {kinds['text']}",
        f"  Table chunks in the index with a description: {described} of {len(tables)}",
        "Papers:",
        *count_lines(report.outcomes, _PAPER_OUTCOMES),
        "Passages:",
        *count_lines(report.outcomes, _PASSAGE_OUTCOMES),
        f"Gemini cost: about ${report.spent_usd:.2f}",
    ]
    if tables and not described:
        lines.append("Warning: no table chunk has a description; rebuild the index first")
    if report.stop_reason is not None:
        lines.append(f"Stopped early: {report.stop_reason}; rerun to continue")
    return "\n".join(lines)
