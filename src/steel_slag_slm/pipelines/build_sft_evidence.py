"""Step B of the v2 fine-tuning data: run each training question through the chat's retrieval.

Every question gets the evidence the chat would build for it (reader, router, tools, package),
searched over training papers only. Then:
- "key_in" (most questions): the passages that answer it must be in the evidence; when the
  search missed them, that paper's best-matching passages replace the lowest-ranked ones.
- "paper_out" (paper_out_percent of them): every passage and table slag of the question's
  own paper is removed, so the answer has to say what the evidence does not cover.
Tables are cut to their most relevant rows and the evidence is given more room
(sft_evidence settings), as the fine-tuned model will get them when served.
Whether the search itself found the key passages is kept too: it measures retrieval.
"""

import hashlib
import json
import logging
import re
import threading
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from steel_slag_slm.agents.evidence_package import build_evidence
from steel_slag_slm.agents.router import ToolResults
from steel_slag_slm.agents.table_fit import TableFit
from steel_slag_slm.config import QuestionRoutingSettings, SftEvidenceSettings
from steel_slag_slm.pipelines.prepare_evidence import PreparedEvidence
from steel_slag_slm.rag.search import SearchHit
from steel_slag_slm.rag.slag_lookup import lookup_of

logger = logging.getLogger(__name__)
Variant = Literal["key_in", "paper_out"]
_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")
_MIN_SENTENCE_CHARS = 30  # shorter pieces ("Table 2.") match by chance
_INSERT_WITHIN = 5  # inserted passages go among the top ones, so the length cut never drops them
_TABLE_QUOTE = re.compile(r"^Table \S+ reports:?")  # step A's way of quoting a table
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_WHOLE_PAPER = 1_000_000  # top_k that returns every chunk of a paper (the reranker scores all)


@dataclass(frozen=True, slots=True)
class TrainingQuestion:
    """One question to build evidence for, with the passages of its paper that answer it."""

    id: str  # "<paper_id>-k<index>": stable across runs, so a rerun skips what is done
    paper_id: str
    question: str
    angle: str
    scope: str
    key_passages: tuple[str, ...]


def read_knowledge_questions(directory: Path) -> list[TrainingQuestion]:
    """The questions of every generate-paper-qa --knowledge file in directory, in file order."""
    questions = []
    for path in sorted(directory.glob("*.json")):
        if path.name.startswith("."):  # "._W123.json": macOS metadata copied by tar or zip
            continue
        paper = json.loads(path.read_text(encoding="utf-8"))
        for index, item in enumerate(paper.get("questions", [])):
            questions.append(
                TrainingQuestion(
                    id=f"{paper['paper_id']}-k{index}",
                    paper_id=paper["paper_id"],
                    question=item["question"],
                    angle=item["angle"],
                    scope=item["scope"],
                    key_passages=tuple(item["evidence"]),
                )
            )
    return questions


def normalized(text: str) -> str:
    """Lowercase letters and digits only: parsed text and quotes differ in symbols and spaces."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _sentences(passage: str) -> list[str]:
    pieces = [normalized(p) for p in _SENTENCE_END.split(passage)]
    long_enough = [p for p in pieces if len(p) >= _MIN_SENTENCE_CHARS]
    return long_enough or [normalized(passage)]


def is_covered(passage: str, text: str) -> bool:
    """Whether at least half of the passage's sentences appear in text, ignoring symbols."""
    target = normalized(text)
    sentences = _sentences(passage)
    return 2 * sum(sentence in target for sentence in sentences) >= len(sentences)


def _numbers(text: str) -> set[float]:
    return {float(number) for number in _NUMBER.findall(text)}


def holds(passage: str, text: str) -> bool:
    """Whether text covers the passage: half its sentences or, for a table read out as a
    sentence ("Table 3 reports: ..."), which no chunk holds word for word, all its numbers."""
    if table := _TABLE_QUOTE.match(passage):
        numbers = _numbers(passage[table.end() :])
        return bool(numbers) and numbers <= _numbers(text)
    return is_covered(passage, text)


def missing_passages(passages: Iterable[str], text: str) -> list[str]:
    """The passages that text does not cover."""
    return [passage for passage in passages if not holds(passage, text)]


def _bucket(question_id: str) -> int:
    return int(hashlib.sha256(question_id.encode()).hexdigest(), 16) % 100


def variant_of(question_id: str, paper_out_percent: int) -> Variant:
    """Assign a question its variant by a hash of its ID, so it never changes between runs."""
    return "paper_out" if _bucket(question_id) < paper_out_percent else "key_in"


def without_paper(results: ToolResults, paper_id: str) -> ToolResults | None:
    """The results with every passage and table slag of paper_id removed; None when one of
    its slags is a similar-slag match, since the match list would change."""
    if results.similar is not None and any(
        match.entry.source_id == paper_id for match in results.similar.matches
    ):
        return None
    lookup = results.lookup
    if lookup is not None and results.similar is None:
        lookup = lookup_of([slag for slag in lookup.slags if slag.entry.source_id != paper_id])
    kept = [hit for hit in results.passages if hit.chunk.paper_id != paper_id]
    return replace(results, passages=kept, lookup=lookup)


def covering_hits(passage: str, candidates: Sequence[SearchHit]) -> list[SearchHit]:
    """The best-ranked candidates that together hold at least half of the passage's sentences
    (a passage can span two chunks); empty if all of them together can't."""
    sentences = _sentences(passage)
    left = set(range(len(sentences)))
    chosen = []
    for hit in candidates:
        text = normalized(hit.chunk.text)
        held = {i for i in left if sentences[i] in text}
        if held:
            chosen.append(hit)
            left -= held
        if 2 * (len(sentences) - len(left)) >= len(sentences):
            return chosen
    return []


def with_key_passages(
    results: ToolResults,
    candidates: Sequence[SearchHit],
    missing: Sequence[str],
    top_k: int,
    question_id: str,
) -> tuple[ToolResults, int, int]:
    """Put the chunks that hold the missing passages among the top passages.

    missing are the key passages the evidence lacks, either because the search missed them
    or because the length cut dropped them; candidates are all of the question's own paper's
    chunks, best first. The chunks that hold them move up, or are added if the search didn't
    return them, ending within the top few so the length cut keeps them; the lowest-ranked
    passages make room, so there are still at most top_k. A passage no chunk holds (its
    quote lost words in parsing) is unmatched; if none is held, the best candidate stands in.
    Returns the results, how many passages were placed and how many were unmatched.
    """
    chosen: list[SearchHit] = []
    unmatched = 0
    for passage in missing:
        hits = covering_hits(passage, candidates)
        unmatched += not hits
        chosen += [hit for hit in hits if hit not in chosen]
    if not chosen and candidates:
        chosen = [candidates[0]]
    if not chosen:
        return results, 0, unmatched
    placed = {(hit.chunk.paper_id, hit.chunk.position) for hit in chosen}
    others = [h for h in results.passages if (h.chunk.paper_id, h.chunk.position) not in placed]
    kept = others[: max(top_k - len(chosen), 0)]
    room = max(min(len(kept), _INSERT_WITHIN - len(chosen)), 0)
    at = _bucket(question_id) % (room + 1)  # varied, not always first
    return replace(results, passages=kept[:at] + chosen + kept[at:]), len(chosen), unmatched


def build_record(
    question: TrainingQuestion,
    prepared: PreparedEvidence,
    search_paper: Callable[[str, str, int], list[SearchHit]],
    top_k: int,
    max_chars: int,
    paper_out_percent: int,
    table_fit: TableFit | None = None,
) -> dict[str, Any]:
    """The training input for one question: its evidence and how it was made."""
    record: dict[str, Any] = {
        "id": question.id,
        "paper_id": question.paper_id,
        "question": question.question,
        "angle": question.angle,
        "scope": question.scope,
        "message_type": prepared.form.message_type,
        "tools": [call.tool for call in prepared.plan.calls],
    }
    if prepared.plan.reply_only:  # the reader took it for small talk: no evidence to train on
        return record | {"status": "reply_only"}

    def package(results: ToolResults) -> str:
        return build_evidence(
            question.question, prepared.plan, prepared.form, results, max_chars, table_fit
        )

    searched = package(prepared.results)  # what the search alone gives, after the cuts
    found = not missing_passages(question.key_passages, searched)
    variant = variant_of(question.id, paper_out_percent)
    results, added, unmatched = prepared.results, 0, 0
    if variant == "paper_out":
        dropped = without_paper(results, question.paper_id)
        if dropped is None:
            variant = "key_in"
        else:
            results = dropped
    if variant == "key_in" and not found:
        candidates = search_paper(question.question, question.paper_id, _WHOLE_PAPER)
        missing = missing_passages(question.key_passages, searched)
        results, added, unmatched = with_key_passages(
            results, candidates, missing, top_k, question.id
        )
    changed = results is not prepared.results
    evidence = package(results) if changed else searched
    return record | {
        "status": "ok",
        "variant": variant,
        "found_by_search": found,
        "passages_added": added,  # key chunks added or moved up
        "key_unmatched": unmatched,  # key passages no chunk of the paper holds
        "key_in_evidence": not missing_passages(question.key_passages, evidence),
        "evidence_papers": sorted({hit.chunk.paper_id for hit in results.passages}),
        "evidence": evidence,
    }


def done_ids(output_dir: Path) -> set[str]:
    """The IDs of the questions already written to output_dir, so a rerun skips them."""
    ids = set()
    for path in output_dir.glob("*.jsonl"):
        ids |= {json.loads(line)["id"] for line in path.read_text().splitlines() if line}
    return ids


def summarize(records: Sequence[dict[str, Any]]) -> list[str]:
    """Report lines: what was built, and how often the search found the key passages."""
    ok = [r for r in records if r.get("status") == "ok"]
    lines = [f"{len(records)} questions: {len(ok)} with evidence, {len(records) - len(ok)} not"]
    if not ok:
        return lines
    found = sum(r["found_by_search"] for r in ok)
    lines.append(f"search found the key passages: {found}/{len(ok)} ({found / len(ok):.0%})")
    for angle in sorted({r["angle"] for r in ok}):
        group = [r for r in ok if r["angle"] == angle]
        hits = sum(r["found_by_search"] for r in group)
        lines.append(f"  {angle:9s} {hits}/{len(group)} ({hits / len(group):.0%})")
    for variant in ("key_in", "paper_out"):
        group = [r for r in ok if r["variant"] == variant]
        with_key = sum(r["key_in_evidence"] for r in group)
        added = sum(r["passages_added"] > 0 for r in group)
        unmatched = sum(r.get("key_unmatched", 0) > 0 for r in group)
        lines.append(
            f"{variant}: {len(group)}, key passages in the evidence {with_key}, "
            f"passages added {added}, quote not found in the paper's text {unmatched}"
        )
    chars = sorted(len(r["evidence"]) for r in ok)
    lines.append(f"evidence length: median {chars[len(chars) // 2]} characters")
    return lines


def read_records(output_dir: Path) -> list[dict[str, Any]]:
    """Every record written to output_dir so far."""
    return [
        json.loads(line)
        for path in sorted(output_dir.glob("*.jsonl"))
        for line in path.read_text().splitlines()
        if line
    ]


def run_sft_evidence(
    questions: Sequence[TrainingQuestion],
    prepare: Callable[[str], PreparedEvidence],
    search_paper: Callable[[str, str, int], list[SearchHit]],
    routing: QuestionRoutingSettings,
    settings: SftEvidenceSettings,
    table_fit: TableFit | None = None,
    over_budget: Callable[[], bool] = lambda: False,
) -> Counter[str]:
    """Build and append each question's record to <output_dir>/<paper_id>.jsonl.

    A question that fails (model or search error), or comes up once over_budget() is true, is
    left out, so the next run does it. Returns how many questions ended in each status.
    """
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    outcomes: Counter[str] = Counter()

    def build_one(question: TrainingQuestion) -> None:
        if over_budget():
            with lock:
                outcomes["over_budget"] += 1
            return
        try:
            record = build_record(
                question,
                prepare(question.question),
                search_paper,
                routing.search_top_k,
                settings.evidence_max_chars,
                settings.paper_out_percent,
                table_fit,
            )
        except Exception:  # one failed question must not stop hours of work
            logger.exception("Evidence failed for %s; a rerun retries it", question.id)
            record = {"status": "failed"}
        with lock:
            outcomes[record["status"]] += 1
            if record["status"] != "failed":  # failed ones are retried by the next run
                path = settings.output_dir / f"{question.paper_id}.jsonl"
                with path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
            done = sum(outcomes.values())
            if done % 25 == 0 or done == len(questions):
                logger.info("%d/%d questions done", done, len(questions))

    with ThreadPoolExecutor(max_workers=settings.concurrency) as pool:
        list(pool.map(build_one, questions))
    return outcomes
