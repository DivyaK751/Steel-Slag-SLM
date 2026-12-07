"""From a user's message to the evidence the answer model reads: read, route, run, package."""

import logging
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import cache

from google.cloud import bigquery

from steel_slag_slm.agents.age_columns import match_ages
from steel_slag_slm.agents.answer_citations import PaperCitations
from steel_slag_slm.agents.evidence_package import build_evidence
from steel_slag_slm.agents.form_examples import ExamplePicker
from steel_slag_slm.agents.named_studies import missing_study_note
from steel_slag_slm.agents.question_form import (
    FormColumn,
    QuestionForm,
    add_seen_values,
    form_columns,
)
from steel_slag_slm.agents.question_reader import read_question
from steel_slag_slm.agents.router import (
    RoutePlan,
    RouteTools,
    ToolName,
    ToolResults,
    add_paper_search,
    plan_route,
    route_steps,
)
from steel_slag_slm.config import (
    QuestionRoutingSettings,
    SimilarSlagSettings,
    SlagCatalogueSettings,
    SlagReference,
)
from steel_slag_slm.data.column_values import read_seen_values
from steel_slag_slm.data.extraction_lookup import SheetCache
from steel_slag_slm.data.slag_catalogue import SlagCatalogueEntry, read_catalogue
from steel_slag_slm.llm.gateway import JsonModel
from steel_slag_slm.llm.prompts import PromptTemplate
from steel_slag_slm.rag.search import SearchHit
from steel_slag_slm.rag.similar_slags import SimilarSlags, SlagProfile, find_similar_slags
from steel_slag_slm.rag.slag_lookup import LOOKUP_SHEETS, SlagLookup, lookup_slags

logger = logging.getLogger(__name__)
_UNREAD = "The question could not be read into a form; the papers were searched with it as typed"


@dataclass(frozen=True, slots=True)
class PreparedEvidence:
    """Every step's output for one message, so each can be inspected or evaluated."""

    form: QuestionForm
    plan: RoutePlan
    results: ToolResults
    evidence: str  # what the answer model reads
    read_seconds: float = 0.0  # time the reader took to fill the form
    is_read: bool = True  # False: the reader gave no valid form, so the message was searched
    running: ToolName | None = None  # the tool running now, while the steps are reported


def load_form_columns(
    client: bigquery.Client, dataset_id: str, max_listed_values: int
) -> list[FormColumn]:
    """The columns the reader may name, with the values the tables hold in short text columns."""
    return add_seen_values(form_columns(), read_seen_values(client, dataset_id, max_listed_values))


def build_route_tools(
    client: bigquery.Client,
    catalogue_settings: SlagCatalogueSettings,
    similar_settings: SimilarSlagSettings,
    reference: SlagReference,
    paper_search: Callable[[str, int], list[SearchHit]],
    data_project: str | None = None,
) -> RouteTools:
    """The router's tools on the real data: the catalogue and sheets in BigQuery, and the
    paper search passed in. The catalogue and the sheets are read once, in the background
    from the start, so questions use them from memory; lookup also reads the slags the
    catalogue lacks from the sheets.

    data_project holds the tables when it differs from the client's (billing) project.
    """
    dataset_id = f"{data_project or client.project}.{catalogue_settings.dataset}"
    table_id = f"{dataset_id}.{catalogue_settings.table}"
    sheets = SheetCache(client, dataset_id, [table.table for table in LOOKUP_SHEETS])

    @cache
    def catalogue() -> tuple[SlagCatalogueEntry, ...]:
        return tuple(read_catalogue(client, table_id))

    def load_tables() -> None:
        try:
            catalogue()
            sheets.load()
        except Exception:  # the first question reads them again and reports the failure
            logger.exception("Reading the extraction tables at startup failed")

    threading.Thread(target=load_tables, name="load-extraction-tables", daemon=True).start()

    def similar(profile: SlagProfile) -> SimilarSlags:
        return find_similar_slags(
            profile, catalogue(), reference, catalogue_settings, similar_settings
        )

    def lookup(
        entries: Sequence[SlagCatalogueEntry] | None,
        narrow: Callable[[SlagLookup], SlagLookup],
    ) -> SlagLookup:
        return lookup_slags(client, dataset_id, entries, catalogue(), narrow, sheets)

    return RouteTools(similar, lookup, paper_search)


def prepare_evidence(
    question: str,
    model: JsonModel,
    prompt: PromptTemplate,
    columns: list[FormColumn],
    tools: RouteTools,
    settings: QuestionRoutingSettings,
    profile: SlagProfile | None = None,
    previous: QuestionForm | None = None,
    examples: ExamplePicker | None = None,
    paper_citations: PaperCitations | None = None,
) -> PreparedEvidence:
    """Read the message, choose and run the tools, and package their results.

    If the reader gives no valid form, the papers are searched with the message as typed.
    An age with no column of its own uses the nearest one, and the papers are searched too.
    examples, if given, picks the worked examples shown to the reader with this message.
    paper_citations, if given, checks that a study the question names by its authors is in
    the evidence, and adds a note when it is not.
    """
    *_, prepared = prepare_steps(
        question,
        model,
        prompt,
        columns,
        tools,
        settings,
        profile,
        previous,
        examples,
        paper_citations,
    )
    return prepared


def prepare_steps(
    question: str,
    model: JsonModel,
    prompt: PromptTemplate,
    columns: list[FormColumn],
    tools: RouteTools,
    settings: QuestionRoutingSettings,
    profile: SlagProfile | None = None,
    previous: QuestionForm | None = None,
    examples: ExamplePicker | None = None,
    paper_citations: PaperCitations | None = None,
) -> Iterator[PreparedEvidence]:
    """prepare_evidence step by step: once the form is read, then as each tool starts (its
    name in running), and last the finished evidence. Earlier ones have no evidence yet."""
    shown = examples.pick(question) if examples else []
    started = time.perf_counter()
    is_read = True
    try:
        form = read_question(question, model, prompt, columns, profile, previous, shown)
    except ValueError as error:
        logger.warning("Reading the question failed, searching the papers instead: %s", error)
        is_read = False
        form = QuestionForm(message_type="question", search_query=question)
        plan = add_paper_search(plan_route(form, None, columns), [_UNREAD])
    else:
        ages = match_ages(question, form, columns)
        form = ages.form
        plan = plan_route(form, profile, columns)
        if ages.notes:
            plan = add_paper_search(plan, ages.notes)
    read_seconds = time.perf_counter() - started
    results = ToolResults(notes=list(plan.notes))
    yield PreparedEvidence(form, plan, results, "", read_seconds, is_read)
    steps = route_steps(
        question,
        plan,
        form,
        tools,
        columns,
        settings.search_top_k,
        settings.min_lookup_papers,
        results,
    )
    for tool in steps:
        yield PreparedEvidence(form, plan, results, "", read_seconds, is_read, tool)
    if paper_citations is not None and not plan.reply_only:
        note = missing_study_note(question, results, paper_citations)
        if note:
            results.notes.append(note)
    evidence = build_evidence(
        question,
        plan,
        form,
        results,
        columns,
        settings.passages_max_chars,
        settings.tables_max_chars,
    )
    yield PreparedEvidence(form, plan, results, evidence, read_seconds, is_read)
