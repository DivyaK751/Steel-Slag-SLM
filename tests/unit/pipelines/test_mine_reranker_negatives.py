from collections.abc import Sequence

import numpy as np

from steel_slag_slm.config import RerankerFinetuneSettings, RerankerLoraSettings
from steel_slag_slm.data.reranker_examples import TrainingQuestion
from steel_slag_slm.pipelines import mine_reranker_negatives as mining
from steel_slag_slm.rag.chunking import passage_for_reranking
from steel_slag_slm.rag.retrieval import TwoStageRetriever, keyword_tokens
from steel_slag_slm.rag.vector_store import VectorStore
from steel_slag_slm.schemas import Chunk

CHUNKS = [
    Chunk("W1", "table", "", "Table 1\n| lime | 10.6 |", 0, paper_title="Lime of BOF slag"),
    Chunk(
        "W1", "text", "", "The lime content was 10.6% by XRF.", 1, paper_title="Lime of BOF slag"
    ),
    Chunk("W1", "text", "", "Lime makes slag expand in roads.", 2, paper_title="Lime of BOF slag"),
    Chunk("W1", "text", "", "Lime and cement were mixed.", 3, paper_title="Lime of BOF slag"),
    Chunk("W2", "text", "", "Lime of 10.6 % in sinter.", 0, paper_title="Sinter lime"),
    Chunk("W2", "text", "", "Cement from sinter.", 1, paper_title="Sinter lime"),
]


class WordScorer:
    """Scores a passage by how many query words it contains."""

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        words = set(keyword_tokens(query))
        return np.array([len(words & set(keyword_tokens(p))) for p in passages], dtype=float)


def _settings(**overrides: object) -> RerankerFinetuneSettings:
    values: dict[str, object] = {
        "negatives_per_question": 2, "prefilter_chunks": 10, "max_train_questions": 10,
        "max_dev_questions": 10, "epochs": 1, "batch_size": 2, "mini_batch_size": 2,
        "in_batch_negatives": 1, "learning_rate": 1e-5, "warmup_ratio": 0.1, "eval_steps": 5,
        "seed": 1, "examples_file_name": "examples.jsonl",
        "lora": RerankerLoraSettings(rank=4, alpha=8, dropout=0.1, learning_rate=1e-4,
                                     target_modules=["query"]),
    }  # fmt: skip
    return RerankerFinetuneSettings(**{**values, **overrides})


def _question(
    position: int = 0, passage: str | None = None, split: str = "train"
) -> TrainingQuestion:
    chunk = CHUNKS[position]
    return TrainingQuestion(
        "W1", position, chunk.kind, split, "What lime content did the BOF slag have?", "10.6",  # type: ignore[arg-type]
        passage_for_reranking(chunk) if passage is None else passage, 1,
    )  # fmt: skip


def _mine(keyword_encoder, questions, **overrides) -> mining.MiningReport:
    store = VectorStore.empty(keyword_encoder.dimension)
    store.add(CHUNKS, keyword_encoder.encode([c.text for c in CHUNKS]))
    retriever = TwoStageRetriever(store, keyword_encoder, WordScorer(), "", 2, candidates=10)
    return mining.mine_examples(
        questions, store.chunks, retriever, WordScorer(), _settings(**overrides)
    )


def test_negatives_skip_own_paper_chunks_that_print_the_answer(keyword_encoder):
    report = _mine(keyword_encoder, [_question()], negatives_per_question=4)

    [example] = report.examples
    assert example.positive == passage_for_reranking(CHUNKS[0])
    assert passage_for_reranking(CHUNKS[1]) not in example.negatives  # also prints 10.6
    assert passage_for_reranking(CHUNKS[4]) in example.negatives  # another study's 10.6
    # Best-scored first: the same paper's lime passages share the most question words
    assert set(example.negatives[:2]) == {passage_for_reranking(CHUNKS[i]) for i in (2, 3)}
    assert example.positive_rank == 1
    assert report.outcomes == {"mined": 1}


def test_questions_whose_passage_changed_or_lack_candidates_give_no_example(keyword_encoder):
    stale = _question(passage="an older version of the chunk")

    report = _mine(keyword_encoder, [stale, _question()], negatives_per_question=9)

    assert report.examples == []
    assert report.outcomes == {"positive_not_in_index": 1, "too_few_candidates": 1}


def test_sample_questions_caps_each_split_the_same_way_every_run():
    questions = [_question(split="train")] * 5 + [_question(split="dev")] * 3
    settings = _settings(max_train_questions=2, max_dev_questions=1)

    sampled = mining.sample_questions(questions, settings)

    assert [q.split for q in sampled] == ["train", "train", "dev"]
    assert sampled == mining.sample_questions(questions, settings)


def test_summary_reports_how_often_the_answer_was_already_first(keyword_encoder):
    report = _mine(keyword_encoder, [_question()])
    assert "Current reranker ranks the answering passage first for" in mining.format_mining_summary(
        report
    )
