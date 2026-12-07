"""Run only the question reader and router over the reader test set and check each form.

No tools run: each question is read into a form and routed the way prepare_evidence does it,
and the form and planned tools are checked against the question's expectations. Results are
written one line per question as they finish.
"""

import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from steel_slag_slm.agents.age_columns import match_ages
from steel_slag_slm.agents.form_examples import ExamplePicker
from steel_slag_slm.agents.question_form import FormColumn, QuestionForm
from steel_slag_slm.agents.question_reader import read_question
from steel_slag_slm.agents.router import add_paper_search, plan_route
from steel_slag_slm.evaluation.reader_checks import failed_checks, is_extra_search_only
from steel_slag_slm.llm.gateway import JsonModel
from steel_slag_slm.llm.prompts import PromptTemplate
from steel_slag_slm.rag.similar_slags import SlagProfile

Reader = Callable[[str, SlagProfile | None, QuestionForm | None], QuestionForm]


def load_reader_eval(path: Path) -> list[dict[str, Any]]:
    """The test questions: id, cat, question, expect, and optional profile and follows."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def load_test_profiles(path: Path) -> dict[str, SlagProfile]:
    """The stored slag profiles the test questions name."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {name: SlagProfile.model_validate(value) for name, value in raw.items()}


def build_reader(
    model: JsonModel, prompt: PromptTemplate, columns: list[FormColumn], picker: ExamplePicker
) -> Reader:
    """Read a message the way the chat does, with the examples most like it."""

    def read(
        question: str, profile: SlagProfile | None, previous: QuestionForm | None
    ) -> QuestionForm:
        return read_question(
            question, model, prompt, columns, profile, previous, picker.pick(question)
        )

    return read


def check_question(
    item: dict[str, Any],
    read: Reader,
    columns: list[FormColumn],
    profiles: dict[str, SlagProfile],
    forms: dict[str, QuestionForm],
) -> dict[str, Any]:
    """Read and route one test question; forms keeps each form for the follow-ups after it."""
    profile = profiles.get(item.get("profile") or "")
    record: dict[str, Any] = {key: item.get(key) for key in ("id", "cat", "question")}
    started = time.perf_counter()
    form_dump, tools, after_ages = None, ["paper_search"], []  # unread: papers searched as typed
    try:
        form = read(item["question"], profile, forms.get(item.get("follows") or ""))
    except ValueError as error:
        record["error"] = str(error)
    else:
        forms[item["id"]] = form
        ages = match_ages(item["question"], form, columns)
        plan = plan_route(ages.form, profile, columns)
        if ages.notes:
            plan = add_paper_search(plan, ages.notes)
        form_dump = form.model_dump()
        tools = [call.tool for call in plan.calls]
        after_ages = ages.form.properties
        record["form"] = form.model_dump(exclude_defaults=True)
    record["tools"] = tools
    record["seconds"] = round(time.perf_counter() - started, 1)
    record["failed"] = failed_checks(form_dump, tools, after_ages, item.get("expect", {}))
    record["pass"] = not record["failed"]
    record["pass_soft"] = record["pass"] or all(map(is_extra_search_only, record["failed"]))
    return record


def run_reader_eval(
    items: list[dict[str, Any]],
    read: Reader,
    columns: list[FormColumn],
    profiles: dict[str, SlagProfile],
    out_path: Path,
) -> Iterator[dict[str, Any]]:
    """Check every question in order, writing and yielding each record as it finishes."""
    forms: dict[str, QuestionForm] = {}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out:
        for item in items:
            record = check_question(item, read, columns, profiles, forms)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            yield record
