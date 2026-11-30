"""Mine hard negatives for the reranker training questions from the live search's candidates.

For each question, paper selection finds the papers the live system would rerank (plus the
question's own paper if it missed it). Their chunks are narrowed to the first-stage
favourites, the current reranker scores them, and its best-scored chunks without the answer
become the negatives: the mistakes the live system would make. A chunk of the question's own
paper that prints the answer is never a negative, since it answers the question too.
"""

import logging
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from steel_slag_slm.config import RerankerFinetuneSettings
from steel_slag_slm.data.reranker_examples import TrainingExample, TrainingQuestion
from steel_slag_slm.evaluation.retrieval_metrics import contains_value
from steel_slag_slm.rag.chunking import passage_for_reranking
from steel_slag_slm.rag.retrieval import PassageScorer, TwoStageRetriever
from steel_slag_slm.schemas import Chunk

logger = logging.getLogger(__name__)
LOG_EVERY = 100  # questions between progress lines


@dataclass
class MiningReport:
    """The mined examples and what happened to each question."""

    examples: list[TrainingExample] = field(default_factory=list)
    outcomes: Counter[str] = field(default_factory=Counter)


def sample_questions(
    questions: Sequence[TrainingQuestion], settings: RerankerFinetuneSettings
) -> list[TrainingQuestion]:
    """Sample up to the configured number of train and dev questions, the same every run."""
    rng = random.Random(settings.seed)
    sampled: list[TrainingQuestion] = []
    for split, limit in (
        ("train", settings.max_train_questions),
        ("dev", settings.max_dev_questions),
    ):
        pool = [question for question in questions if question.split == split]
        sampled += rng.sample(pool, min(limit, len(pool)))
    return sampled


def mine_examples(
    questions: Sequence[TrainingQuestion],
    chunks: Sequence[Chunk],
    retriever: TwoStageRetriever,
    scorer: PassageScorer,
    settings: RerankerFinetuneSettings,
) -> MiningReport:
    """Mine negatives for each question over the retriever's store, whose chunks are given.

    The store must leave out the retrieval test papers, so none of their text is trained on.
    """
    rows = {(chunk.paper_id, chunk.position): row for row, chunk in enumerate(chunks)}
    rows_by_paper: dict[str, list[int]] = {}
    for row, chunk in enumerate(chunks):
        rows_by_paper.setdefault(chunk.paper_id, []).append(row)
    report = MiningReport()
    for done, question in enumerate(questions, start=1):
        outcome = _mine_one(question, chunks, rows, rows_by_paper, retriever, scorer, settings)
        if isinstance(outcome, TrainingExample):
            report.examples.append(outcome)
            report.outcomes["mined"] += 1
        else:
            report.outcomes[outcome] += 1
        if done % LOG_EVERY == 0:
            logger.info("%d of %d questions mined: %s", done, len(questions), dict(report.outcomes))
    return report


def _mine_one(
    question: TrainingQuestion,
    chunks: Sequence[Chunk],
    rows: dict[tuple[str, int], int],
    rows_by_paper: dict[str, list[int]],
    retriever: TwoStageRetriever,
    scorer: PassageScorer,
    settings: RerankerFinetuneSettings,
) -> TrainingExample | str:
    """Return the question's example, or why it gave none."""
    positive_row = rows.get((question.paper_id, question.position))
    # The index may have been rebuilt since the question was written
    if positive_row is None or passage_for_reranking(chunks[positive_row]) != question.passage:
        return "positive_not_in_index"
    fused = retriever.fused_scores(question.query)
    papers = retriever.papers_of(fused)
    candidates = [
        row
        for paper_id in sorted(papers | {question.paper_id})
        for row in rows_by_paper.get(paper_id, [])
        if row != positive_row and not _answers_too(chunks[row], question)
    ]
    candidates = sorted(candidates, key=lambda row: -fused.get(row, 0.0))
    candidates = candidates[: settings.prefilter_chunks]
    if len(candidates) < settings.negatives_per_question:
        return "too_few_candidates"
    passages = [question.passage, *(passage_for_reranking(chunks[row]) for row in candidates)]
    scores = np.asarray(scorer.score(question.query, passages))
    best_first = np.argsort(-scores[1:], kind="stable")[: settings.negatives_per_question]
    return TrainingExample(
        query=question.query,
        positive=question.passage,
        negatives=tuple(passages[1 + int(i)] for i in best_first),
        split=question.split,
        paper_id=question.paper_id,
        kind=question.kind,
        positive_rank=1 + int((scores[1:] > scores[0]).sum()),
    )


def _answers_too(chunk: Chunk, question: TrainingQuestion) -> bool:
    """True when a chunk of the question's own paper prints its answer (even inside a longer
    number, to be safe), so it may answer the question as well."""
    return chunk.paper_id == question.paper_id and contains_value(chunk.text, question.answer)


def format_mining_summary(report: MiningReport) -> str:
    """Counts, and how often the current reranker already ranked the answer first."""
    ranks = [example.positive_rank for example in report.examples]
    first = sum(1 for rank in ranks if rank == 1)
    lines = [f"Questions: {dict(report.outcomes)}"]
    if ranks:
        lines.append(
            f"Current reranker ranks the answering passage first for {first} of {len(ranks)} "
            f"({first / len(ranks):.0%}); in the top 5 for "
            f"{sum(1 for rank in ranks if rank <= 5) / len(ranks):.0%}"
        )
    return "\n".join(lines)
