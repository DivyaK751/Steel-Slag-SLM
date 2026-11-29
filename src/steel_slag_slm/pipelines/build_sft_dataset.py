"""Turn the Q&A pairs written from papers into chat examples for supervised fine-tuning.

A "general" pair becomes a question-only chat. A "paper_specific" pair becomes a grounded
chat: its evidence passages, mixed with passages from other questions of the same paper,
are given as labelled sources, and the answer cites them. A sample of paper-specific
questions is also paired with another paper's passages and answered with a refusal.
Papers are split into train, val and test, and each split is written as a JSONL file.
"""

import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from steel_slag_slm.config import SftDatasetSettings
from steel_slag_slm.data.paper_qa_pairs import (
    NUMBER,
    evidence_was_found,
    is_about_steel_slag,
    needs_generalizing,
    numbers_are_backed,
    rewrite_problems,
)
from steel_slag_slm.llm.prompts import PromptTemplate
from steel_slag_slm.schemas import ChatMessage, SftExample

Split = Literal["train", "val", "test"]
SPLITS: tuple[Split, ...] = ("train", "val", "test")

REFUSALS = (
    "The sources provided do not answer this question, so I can't answer it from them.",
    "None of the sources given covers this, so I can't answer it from them.",
    "The provided sources don't contain this information; they discuss other aspects of the topic.",
)
# A sentence cites a passage that shares a number with it, or this share of its words
MIN_SHARED_WORDS = 0.5
_TERM = re.compile(rf"[a-z]{{4,}}|{NUMBER.pattern}")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")


def paper_split(paper_id: str, val_percent: int, test_percent: int) -> Split:
    """Assign a paper to a split by a hash of its ID, so it never moves between rebuilds."""
    bucket = int(hashlib.sha256(paper_id.encode()).hexdigest(), 16) % 100
    if bucket < val_percent:
        return "val"
    if bucket < val_percent + test_percent:
        return "test"
    return "train"


def usable_pairs(paper: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    """Return (index, pair) for the pairs worth training on, in the paper's order.

    Dropped: pairs not about steel slag, and pairs none of whose evidence was found in the
    paper (likely made up). Also left out, since generalize-paper-qa rewrites them without
    numbers: pairs whose answer has a number the evidence lacks, general pairs with any
    number (trained without sources, the model would recite one study's values), and
    paper-specific pairs whose evidence is not in English (the sources would be).
    """
    kept = []
    for index, pair in enumerate(paper["questions"]):
        if not evidence_was_found(pair) or not is_about_steel_slag(pair):
            continue
        if not numbers_are_backed(pair) or needs_generalizing(pair):
            continue
        kept.append((index, pair))
    return kept


def cite_sentences(answer: str, passages: dict[str, str]) -> str:
    """Put the labels of the passages that support each answer sentence at its end.

    If no sentence matches a passage, every label goes on the last sentence, since the
    passages are the answer's evidence.
    """
    sentences = _SENTENCE_BREAK.split(answer.strip())
    cited = []
    any_cited = False
    for sentence in sentences:
        labels = [label for label, text in passages.items() if _supports(text, sentence)]
        any_cited = any_cited or bool(labels)
        cited.append(_with_labels(sentence, labels))
    if not any_cited:
        cited[-1] = _with_labels(sentences[-1], list(passages))
    return " ".join(cited)


def _supports(passage: str, sentence: str) -> bool:
    sentence_terms = set(_TERM.findall(sentence.lower()))
    shared = sentence_terms & set(_TERM.findall(passage.lower()))
    # Two-digit or decimal numbers are specific enough on their own; "3" or "28" may not be
    if any(term[0].isdigit() and (len(term) > 2 or "." in term) for term in shared):
        return True
    return bool(sentence_terms) and len(shared) / len(sentence_terms) >= MIN_SHARED_WORDS


def _with_labels(sentence: str, labels: list[str]) -> str:
    if not labels:
        return sentence
    tags = "".join(f"[{label}]" for label in labels)
    body, end = (sentence[:-1], sentence[-1]) if sentence[-1:] in ".!?" else (sentence, "")
    return f"{body} {tags}{end}"


def build_split_examples(
    papers: list[dict[str, Any]],
    prompt: PromptTemplate,
    settings: SftDatasetSettings,
    split: Split,
) -> list[SftExample]:
    """Build the shuffled examples of one split from the papers assigned to it."""
    rng = random.Random(f"{settings.seed}-{split}")
    usable = {paper["paper_id"]: (paper, usable_pairs(paper)) for paper in papers}
    examples: list[SftExample] = []
    grounded: list[tuple[str, int, dict[str, Any]]] = []
    seen: set[tuple[str, str]] = set()
    for paper_id, (paper, pairs) in sorted(usable.items()):
        specific = [pair for _, pair in pairs if pair["scope"] == "paper_specific"]
        for index, pair in pairs:
            general = pair["scope"] == "general"
            key = ("" if general else paper_id, " ".join(_TERM.findall(pair["question"].lower())))
            if key in seen:
                continue
            seen.add(key)
            if general:
                examples.append(_example(paper_id, index, pair, "general", prompt, None))
                continue
            others = [other for other in specific if other is not pair]
            distractors = rng.sample(others, min(settings.distractor_questions, len(others)))
            sources, answer = _grounded(pair, distractors, paper["title"], rng)
            examples.append(_example(paper_id, index, pair, "grounded", prompt, sources, answer))
            grounded.append((paper_id, index, pair))
        for rewrite in paper.get("generalized", []):
            key = ("", " ".join(_TERM.findall(rewrite["question"].lower())))
            if key not in seen:
                seen.add(key)
                index = rewrite["source_index"]
                examples.append(_example(paper_id, index, rewrite, "generalized", prompt, None))
    examples += _refusals(grounded, usable, prompt, settings, rng)
    rng.shuffle(examples)
    return examples


def _grounded(
    pair: dict[str, Any], distractors: list[dict[str, Any]], title: str, rng: random.Random
) -> tuple[str, str]:
    """Label the pair's evidence mixed with the distractors' and cite it in the answer."""
    own = list(dict.fromkeys(pair["evidence"]))
    other = [text for d in distractors for text in d["evidence"] if text not in own]
    passages = own + list(dict.fromkeys(other))
    rng.shuffle(passages)
    labels = {text: f"P{number}" for number, text in enumerate(passages, start=1)}
    answer = cite_sentences(pair["answer"], {labels[text]: text for text in own})
    return _sources_block(passages, title), answer


def _refusals(
    grounded: list[tuple[str, int, dict[str, Any]]],
    usable: dict[str, tuple[dict[str, Any], list[tuple[int, dict[str, Any]]]]],
    prompt: PromptTemplate,
    settings: SftDatasetSettings,
    rng: random.Random,
) -> list[SftExample]:
    """Pair a sample of grounded questions with another paper's passages and a refusal."""
    count = round(settings.refusal_fraction * len(grounded))
    other_papers = [paper_id for paper_id, (_, pairs) in usable.items() if pairs]
    if count == 0 or len(other_papers) < 2:
        return []
    refusals = []
    for paper_id, index, pair in rng.sample(grounded, count):
        other_id = rng.choice([other for other in other_papers if other != paper_id])
        other_paper, other_pairs = usable[other_id]
        picked = rng.sample(other_pairs, min(settings.distractor_questions + 1, len(other_pairs)))
        passages = list(dict.fromkeys(text for _, p in picked for text in p["evidence"]))
        sources = _sources_block(passages, other_paper["title"])
        refusal = _example(paper_id, index, pair, "refusal", prompt, sources, rng.choice(REFUSALS))
        refusals.append(refusal)
    return refusals


def _sources_block(passages: list[str], title: str) -> str:
    return "\n\n".join(
        f"[P{number}] {title}\n{text}" for number, text in enumerate(passages, start=1)
    )


def _example(
    paper_id: str,
    index: int,
    pair: dict[str, Any],
    kind: Literal["general", "generalized", "grounded", "refusal"],
    prompt: PromptTemplate,
    sources: str | None,
    answer: str | None = None,
) -> SftExample:
    question = pair["question"].strip()
    user = question if sources is None else prompt.render_input(question=question, sources=sources)
    suffix = {"refusal": "-refusal", "generalized": "-gen"}.get(kind, "")
    return SftExample(
        id=f"{paper_id}-q{index:02d}{suffix}",
        paper_id=paper_id,
        kind=kind,
        type=pair["type"],
        style=pair["style"],
        difficulty=pair["difficulty"],
        messages=[
            ChatMessage(role="system", content=prompt.instruction.strip()),
            ChatMessage(role="user", content=user.strip()),
            ChatMessage(role="assistant", content=(answer or pair["answer"]).strip()),
        ],
    )


@dataclass
class SftDatasetReport:
    """What a build wrote, per split."""

    papers: Counter[str] = field(default_factory=Counter)
    examples: dict[str, Counter[str]] = field(default_factory=dict)  # split -> kind -> count
    pairs_dropped: int = 0
    # Characters across all messages; about 4 per token, for a training-time estimate
    chars: Counter[str] = field(default_factory=Counter)


def run_build_sft_dataset(
    settings: SftDatasetSettings, prompt: PromptTemplate, out_dir: Path | None = None
) -> SftDatasetReport:
    """Read every paper's pairs, build the examples, and write <split>.jsonl per split."""
    out_dir = out_dir or settings.output_dir
    papers = [json.loads(path.read_text()) for path in sorted(settings.qa_dir.glob("W*.json"))]
    for paper in papers:
        paper["generalized"] = generalized_pairs(settings.general_dir, paper)
    by_split: dict[Split, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    for paper in papers:
        split = paper_split(paper["paper_id"], settings.val_percent, settings.test_percent)
        by_split[split].append(paper)
    report = SftDatasetReport()
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, split_papers in by_split.items():
        examples = build_split_examples(split_papers, prompt, settings, split)
        _write_jsonl(out_dir / f"{split}.jsonl", examples)
        report.papers[split] = len(split_papers)
        report.examples[split] = Counter(example.kind for example in examples)
        report.chars[split] = sum(
            len(message.content) for example in examples for message in example.messages
        )
    total_pairs = sum(len(paper["questions"]) for paper in papers)
    answered = sum(count for split in SPLITS for kind, count in report.examples[split].items()
                   if kind in ("general", "grounded"))  # fmt: skip
    report.pairs_dropped = total_pairs - answered
    return report


def generalized_pairs(general_dir: Path, paper: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the paper's general rewrites with no slip, or [] if it has none yet."""
    path = general_dir / f"{paper['paper_id']}.json"
    if not path.exists():
        return []
    # Checked again here against the original pair, not read from the file, so a fixed
    # check applies to files written before it
    return [
        rewrite
        for rewrite in json.loads(path.read_text())["pairs"]
        if not rewrite_problems(
            paper["questions"][rewrite["source_index"]], rewrite["question"], rewrite["answer"]
        )
    ]


def _write_jsonl(path: Path, examples: list[SftExample]) -> None:
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as file:
        for example in examples:
            file.write(example.model_dump_json() + "\n")
    temporary.replace(path)  # a crash never leaves a half-written split


def format_sft_dataset_summary(report: SftDatasetReport, out_dir: Path) -> str:
    """Return a table of examples per split and kind, with a rough token count."""
    kinds = ("general", "generalized", "grounded", "refusal")
    header = "".join(f"{name:>13}" for name in ("papers", *kinds, "total", "~tokens"))
    lines = [f"Fine-tuning examples ({out_dir})", f"{'':6}{header}"]
    for split in SPLITS:
        counts = report.examples.get(split, Counter())
        row = [report.papers[split], *(counts[kind] for kind in kinds), counts.total()]
        lines.append(
            f"{split:6}" + "".join(f"{value:>13,}" for value in row)
            + f"{report.chars[split] // 4:>13,}"
        )  # fmt: skip
    lines.append(
        f"Original pairs not used as they are (evidence not found, non-English sources, "
        f"numbers not in the evidence, repeats): {report.pairs_dropped}"
    )
    return "\n".join(lines)
