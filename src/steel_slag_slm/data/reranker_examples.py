"""Records of reranker training data, saved as JSON lines next to the search index."""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Literal

from steel_slag_slm.schemas import ChunkKind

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


@dataclass(frozen=True, slots=True)
class TrainingExample:
    """A question with its answering passage and the passages the reranker must rank below it."""

    query: str
    positive: str
    negatives: tuple[str, ...]  # best-scored first by the reranker they were mined with
    split: Split
    paper_id: str
    kind: ChunkKind
    # Where that reranker ranked the positive among it and every candidate (1: first)
    positive_rank: int


def records_to_jsonl(records: Sequence[TrainingQuestion] | Sequence[TrainingExample]) -> str:
    """One JSON object per record and line, in the order given."""
    return "".join(json.dumps(asdict(record), ensure_ascii=False) + "\n" for record in records)


def questions_from_jsonl(text: str) -> list[TrainingQuestion]:
    """Read questions written by records_to_jsonl; blank text gives none."""
    return [TrainingQuestion(**json.loads(line)) for line in _lines(text)]


def examples_from_jsonl(text: str) -> list[TrainingExample]:
    """Read examples written by records_to_jsonl; blank text gives none."""
    examples = []
    for line in _lines(text):
        record = json.loads(line)
        examples.append(TrainingExample(**{**record, "negatives": tuple(record["negatives"])}))
    return examples


def _lines(text: str) -> list[str]:
    """The non-blank lines of JSON lines text.

    Split on "\n" only: str.splitlines also breaks at characters such as U+2028 and U+0085,
    which JSON leaves unescaped inside strings copied from PDFs.
    """
    return [line for line in text.split("\n") if line.strip()]
