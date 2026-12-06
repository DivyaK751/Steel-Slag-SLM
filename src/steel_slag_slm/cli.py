"""Command-line entry points."""

import argparse
import asyncio
import json
import logging
import os
import re
import subprocess
import textwrap
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from google.adk.runners import Runner
from google.cloud import bigquery

from steel_slag_slm.agents.abstract_extractor import build_extractor_agent
from steel_slag_slm.agents.answer_writer import TextModel, unknown_citations, write_answer
from steel_slag_slm.agents.data_extractor import build_data_extractor_agent
from steel_slag_slm.agents.extraction_judge import build_adjudicator_agent, build_judge_agent
from steel_slag_slm.agents.figure_reader import build_figure_reader_agent
from steel_slag_slm.agents.paper_qa_writer import build_paper_qa_agent, build_qa_generalizer_agent
from steel_slag_slm.agents.relevance_screener import build_screener_agent
from steel_slag_slm.agents.runner import build_runner
from steel_slag_slm.agents.small_talk_writer import write_messages, write_reply
from steel_slag_slm.agents.table_describer import build_table_describer_agent
from steel_slag_slm.agents.table_fit import TableFit
from steel_slag_slm.agents.table_question_writer import write_table_questions
from steel_slag_slm.agents.training_answer import AnswerPrompts
from steel_slag_slm.config import (
    RETRIEVAL_EVAL_PATH,
    AnswerSettings,
    DataExtractionSettings,
    ScreeningSettings,
    Settings,
    SftEvidenceSettings,
    load_abstract_extraction_settings,
    load_answer_settings,
    load_benchmark_split,
    load_data_extraction_settings,
    load_drive_connection_settings,
    load_embedding_settings,
    load_evaluation_settings,
    load_extraction_judge_settings,
    load_extraction_tables_settings,
    load_figure_extraction_settings,
    load_figure_reading_settings,
    load_gcp_settings,
    load_llm_gateway_settings,
    load_paper_qa_general_settings,
    load_paper_qa_settings,
    load_pdf_parsing_settings,
    load_retrieval_eval_set,
    load_screening_settings,
    load_settings,
    load_sft_answer_settings,
    load_sft_comparison_settings,
    load_sft_dataset_settings,
    load_sft_evidence_settings,
    load_sft_training_settings,
    load_sft_v2_dataset_settings,
    load_slag_catalogue_settings,
    load_slag_reference,
    load_small_talk_settings,
    load_table_description_settings,
    load_table_qa_settings,
)
from steel_slag_slm.data import parsed_index
from steel_slag_slm.data.drive_storage import (
    build_drive_service,
    find_subfolder_id,
    list_paper_titles,
)
from steel_slag_slm.data.embedding_store import load_store
from steel_slag_slm.data.extraction_export import export_workbook
from steel_slag_slm.data.extraction_runs import (
    ensure_run_tables,
    read_run,
    read_run_rows,
    record_run,
    replace_evaluation,
    set_run_cost,
)
from steel_slag_slm.data.extraction_tables import ensure_extraction_tables
from steel_slag_slm.data.figure_detection import build_figure_converter
from steel_slag_slm.data.openalex import OpenAlexClient
from steel_slag_slm.data.paper_registry import build_bigquery_client
from steel_slag_slm.data.reference_workbook import read_reference_rows
from steel_slag_slm.data.slag_catalogue import read_catalogue
from steel_slag_slm.evaluation.extraction_report import (
    SCORE_COLUMNS,
    VALUE_COLUMNS,
    format_summary,
    format_table,
    format_value_summary,
    save_workbook,
    summary_rows,
    value_rows,
    write_report,
)
from steel_slag_slm.evaluation.figure_checks import total_checks
from steel_slag_slm.evaluation.value_metrics import count_values
from steel_slag_slm.exceptions import PapersNotFoundError, PromotionError
from steel_slag_slm.llm.costs import estimate_cost_usd
from steel_slag_slm.llm.gateway import GatewayClient
from steel_slag_slm.llm.prompts import PromptTemplate, load_prompt
from steel_slag_slm.llm.vertex_json import VertexJsonModel
from steel_slag_slm.pipelines.assistant_setup import build_assistant, build_retrieval
from steel_slag_slm.pipelines.background_figure_reader import BackgroundFigureReader
from steel_slag_slm.pipelines.build_index import run_build_index
from steel_slag_slm.pipelines.build_sft_answers import (
    answer_with_checks,
    run_sft_answers,
    select_records,
    summarize_answers,
)
from steel_slag_slm.pipelines.build_sft_dataset import (
    format_sft_dataset_summary,
    paper_split,
    run_build_sft_dataset,
)
from steel_slag_slm.pipelines.build_sft_evidence import (
    TrainingQuestion,
    missing_passages,
    read_knowledge_questions,
    run_sft_evidence,
    summarize,
)
from steel_slag_slm.pipelines.build_sft_v2_dataset import (
    build_examples,
    summarize_examples,
    write_split,
)
from steel_slag_slm.pipelines.build_slag_catalogue import run_catalogue_build
from steel_slag_slm.pipelines.build_small_talk import run_small_talk, stored_messages, with_ids
from steel_slag_slm.pipelines.build_table_qa import paper_order, run_table_qa, summarize_table_qa
from steel_slag_slm.pipelines.compare_extraction import compare_runs
from steel_slag_slm.pipelines.describe_tables import (
    format_description_summary,
    run_table_description,
)
from steel_slag_slm.pipelines.drive_folders import connect_to_parsed_folder, index_folder_id
from steel_slag_slm.pipelines.evaluate_retrieval import (
    format_retrieval_report,
    run_corpus_eval,
    run_retrieval_eval,
)
from steel_slag_slm.pipelines.evaluate_screening import run_evaluation
from steel_slag_slm.pipelines.export_parsed import run_export_parsed
from steel_slag_slm.pipelines.extract_data import load_parsed_paper, run_data_extraction
from steel_slag_slm.pipelines.extract_figures import collect_pdf_paths, run_figure_extraction
from steel_slag_slm.pipelines.fetch_papers import run_fetch
from steel_slag_slm.pipelines.fill_abstracts import run_fill_abstracts
from steel_slag_slm.pipelines.generalize_paper_qa import (
    format_generalize_summary,
    run_generalize_paper_qa,
)
from steel_slag_slm.pipelines.generate_paper_qa import format_paper_qa_summary, run_paper_qa
from steel_slag_slm.pipelines.jsonl_records import done_ids, read_records, remove_records
from steel_slag_slm.pipelines.judge_extraction import adjudicate_run, judge_run
from steel_slag_slm.pipelines.paper_selection import select_papers
from steel_slag_slm.pipelines.parse_pdfs import format_parse_summary, run_pdf_parsing
from steel_slag_slm.pipelines.prepare_evidence import PreparedEvidence, prepare_evidence
from steel_slag_slm.pipelines.promote_extraction import run_promotion
from steel_slag_slm.pipelines.read_figures import (
    list_paper_dirs,
    run_figure_reading,
    summarize_costs,
)
from steel_slag_slm.pipelines.screen_papers import run_screening
from steel_slag_slm.pipelines.search_index import run_search
from steel_slag_slm.pipelines.sync_registry import run_registry_sync
from steel_slag_slm.rag.embeddings import Embedder
from steel_slag_slm.rag.retrieval import CrossEncoderScorer, TwoStageRetriever
from steel_slag_slm.rag.row_ranking import rank_texts
from steel_slag_slm.rag.similar_slags import SlagProfile
from steel_slag_slm.rag.slag_lookup import lookup_slags
from steel_slag_slm.rag.token_budget import load_token_budget
from steel_slag_slm.schemas import ChunkKind, ExtractionRun, KnowledgeQuestionSet, PaperQuestionSet

logger = logging.getLogger(__name__)


def _setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def _build_openalex_client(settings: Settings) -> OpenAlexClient:
    return OpenAlexClient(
        settings.openalex_api_key.get_secret_value(), settings.contact_email, settings.fetch
    )


def _build_drive_service(settings: Settings) -> Any:
    return build_drive_service(
        settings.google_service_account_file,
        settings.google_oauth_client_file,
        settings.google_oauth_token_file,
    )


def _build_registry_client(settings: Settings) -> bigquery.Client | None:
    if not settings.gcp_project:
        return None
    return build_bigquery_client(settings.gcp_project, settings.gcp_credentials_file)


def _print_remaining_budget(client: OpenAlexClient) -> None:
    if client.remaining_budget_usd is not None:
        print(f"Remaining OpenAlex budget today: ${client.remaining_budget_usd:.3f}")


def _quiet_gemini_logs() -> None:
    # These log every Gemini request at INFO, which buries the per-paper results
    for noisy_logger in ("httpx", "google_genai", "google_adk"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)


def _build_screening(
    model: str | None = None,
) -> tuple[ScreeningSettings, PromptTemplate, Runner, bigquery.Client]:
    """Set up logging, settings, prompt, agent and BigQuery for the screening commands.

    model, if given, replaces the configured model for this run only.
    """
    _setup_logging()
    _quiet_gemini_logs()
    gcp = load_gcp_settings()
    settings = load_screening_settings()
    if model:
        settings = settings.model_copy(update={"model": model})
    if gcp.credentials_file:
        # Gemini uses ADC; on GitHub this variable otherwise points at the Drive sign-in file
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(gcp.credentials_file)
    prompt = load_prompt(settings.prompt_name)
    runner = build_runner(build_screener_agent(settings, prompt))
    return settings, prompt, runner, build_bigquery_client(gcp.project, gcp.credentials_file)


def _git_commit() -> str:
    """Short hash of the code being evaluated, marked if there are uncommitted changes."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit} (+ uncommitted changes)" if dirty else commit


def fetch_papers() -> None:
    """Download new relevant papers into the shared Drive folder."""
    parser = argparse.ArgumentParser(description=fetch_papers.__doc__)
    parser.add_argument(
        "--max-papers",
        type=int,
        default=None,
        help="stop after adding this many papers (default: run until the daily budget is used)",
    )
    args = parser.parse_args()
    _setup_logging()

    settings = load_settings()
    client = _build_openalex_client(settings)
    registry_client = _build_registry_client(settings)
    if registry_client is None:
        logger.warning("GOOGLE_CLOUD_PROJECT is not set; skipping the BigQuery registry")
    outcomes = run_fetch(
        settings, _build_drive_service(settings), client, args.max_papers, registry_client
    )

    print("Summary:", dict(outcomes))
    _print_remaining_budget(client)


def sync_registry() -> None:
    """Add a BigQuery registry row for every paper in Drive that doesn't have one yet."""
    argparse.ArgumentParser(description=sync_registry.__doc__).parse_args()
    _setup_logging()

    settings = load_settings()
    registry_client = _build_registry_client(settings)
    if registry_client is None:
        raise SystemExit("Set GOOGLE_CLOUD_PROJECT in .env to the project that holds BigQuery")
    client = _build_openalex_client(settings)
    outcomes = run_registry_sync(settings, _build_drive_service(settings), client, registry_client)

    print("Summary:", dict(outcomes))
    _print_remaining_budget(client)


def create_extraction_tables() -> None:
    """Create the BigQuery tables (one per input-workbook sheet) for extracted paper data."""
    argparse.ArgumentParser(description=create_extraction_tables.__doc__).parse_args()
    _setup_logging()
    gcp = load_gcp_settings()
    client = build_bigquery_client(gcp.project, gcp.credentials_file)
    for table_id in ensure_extraction_tables(client, load_extraction_tables_settings()):
        print("Ready:", table_id)


def export_extraction() -> None:
    """Export the nine extraction tables from BigQuery to one Excel workbook."""
    parser = argparse.ArgumentParser(description=export_extraction.__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="where to save the .xlsx (default: a timestamped file in reports/extraction/)",
    )
    args = parser.parse_args()
    _setup_logging()
    gcp = load_gcp_settings()
    settings = load_extraction_tables_settings()
    client = build_bigquery_client(gcp.project, gcp.credentials_file)
    output = args.output or (
        settings.export_dir / f"steel_slag_extraction_{datetime.now():%Y%m%d_%H%M%S}.xlsx"
    )
    row_counts = export_workbook(client, f"{client.project}.{settings.dataset}", output)
    for table, count in row_counts.items():
        print(f"{table:32} {count} rows")
    print("Saved:", output)


def screen_papers() -> None:
    """Fill the relevance columns of unscreened papers in BigQuery using Gemini."""
    parser = argparse.ArgumentParser(description=screen_papers.__doc__)
    parser.add_argument(
        "--max-papers",
        type=int,
        default=None,
        help="stop after screening this many papers (default: all unscreened papers)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="log the decisions without writing them to BigQuery",
    )
    args = parser.parse_args()
    settings, prompt, runner, bq_client = _build_screening()
    outcomes = asyncio.run(
        run_screening(settings, bq_client, runner, prompt, args.max_papers, args.dry_run)
    )
    print("Summary:", dict(outcomes))


def evaluate_screening() -> None:
    """Screen the human-labelled papers and save an Excel report comparing the two."""
    parser = argparse.ArgumentParser(description=evaluate_screening.__doc__)
    parser.add_argument(
        "--model",
        default=None,
        help="Gemini model to evaluate, e.g. gemini-4-argon (default: the one in base.yaml)",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="also save this run's answers in the labels table, replacing the previous run's",
    )
    args = parser.parse_args()
    settings, prompt, runner, bq_client = _build_screening(args.model)
    evaluation = load_evaluation_settings(settings.papers_table)
    run_info = {
        "Run at": datetime.now().isoformat(timespec="seconds"),
        "Model": settings.model,
        "Temperature": settings.temperature,
        "Prompt": f"{prompt.name} v{prompt.version}",
        "Git commit": _git_commit(),
    }
    path, metrics, updated = asyncio.run(
        run_evaluation(settings, evaluation, bq_client, runner, prompt, run_info, args.write)
    )
    accuracy = "n/a" if metrics.accuracy is None else f"{metrics.accuracy:.0%}"
    print(
        f"Agreed with humans on {metrics.matched}/{metrics.labelled} labelled papers ({accuracy})"
    )
    print(f"Report: {path}")
    if args.write:
        print(f"Updated {updated} rows in {evaluation.labels_table}")


def _build_background_reader(max_gemini_usd: float | None) -> BackgroundFigureReader:
    """Set up Gemini figure reading for parse-pdfs, capped at the given or configured budget."""
    _quiet_gemini_logs()
    settings = load_figure_reading_settings()
    prompt = load_prompt(settings.prompt_name)
    runner = build_runner(build_figure_reader_agent(settings, prompt))
    budget = max_gemini_usd if max_gemini_usd is not None else settings.max_run_usd
    return BackgroundFigureReader(runner, prompt, settings, budget)


def parse_pdfs() -> None:
    """Parse unprocessed screened-paper PDFs and save results to Drive."""
    parser = argparse.ArgumentParser(description=parse_pdfs.__doc__)
    parser.add_argument(
        "--max-papers",
        type=int,
        default=None,
        help="stop after parsing this many unindexed papers (default: all)",
    )
    parser.add_argument(
        "--reparse",
        action="store_true",
        help="reparse current successful papers",
    )
    parser.add_argument(
        "--retry-skipped",
        action="store_true",
        help="retry deliberately skipped papers",
    )
    parser.add_argument(
        "--output-folder",
        default=None,
        help="override the parsed Drive folder name",
    )
    parser.add_argument(
        "--paper-ids",
        nargs="+",
        default=None,
        help="parse only these OpenAlex IDs from the source table (default: every paper)",
    )
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="write only parsed.json; keep figure boxes and captions but upload no PNGs",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="papers parsed at once, each in its own process (default: 1)",
    )
    parser.add_argument(
        "--no-figure-reading",
        action="store_true",
        help="parse only; don't send figures to Gemini",
    )
    parser.add_argument(
        "--max-gemini-usd",
        type=float,
        default=None,
        help=(
            "stop calling Gemini once this run's estimated cost reaches this "
            "(default: figure_reading.max_run_usd in configs/base.yaml)"
        ),
    )
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="don't update the folder's search index after parsing",
    )
    args = parser.parse_args()
    if args.max_papers is not None and args.max_papers <= 0:
        parser.error("--max-papers must be greater than zero")
    if args.workers <= 0:
        parser.error("--workers must be greater than zero")
    if args.max_gemini_usd is not None and args.max_gemini_usd <= 0:
        parser.error("--max-gemini-usd must be greater than zero")

    _setup_logging()
    parsing_settings = load_pdf_parsing_settings()

    if args.output_folder is not None:
        parsing_settings = parsing_settings.model_copy(
            update={"output_folder_name": args.output_folder}
        )
    drive_settings = load_drive_connection_settings()
    gcp_settings = load_gcp_settings()

    drive_service = build_drive_service(
        drive_settings.service_account_file,
        drive_settings.oauth_client_file,
        drive_settings.oauth_token_file,
    )
    bigquery_client = build_bigquery_client(
        gcp_settings.project,
        gcp_settings.credentials_file,
    )
    reader = None if args.no_figure_reading else _build_background_reader(args.max_gemini_usd)
    try:
        outcomes = run_pdf_parsing(
            parsing_settings,
            bigquery_client,
            drive_service,
            drive_settings.folder_id,
            args.max_papers,
            args.paper_ids,
            figure_settings=load_figure_extraction_settings(),
            reparse=args.reparse,
            retry_skipped=args.retry_skipped,
            store_images=not args.json_only,
            workers=args.workers,
            figure_reader=reader,
        )
    finally:
        if reader is not None:
            reader.close()
    print(format_parse_summary(outcomes, parsing_settings.output_folder_name))
    if reader is not None:
        print(f"Gemini cost of figure reading in this run: about ${reader.spent_usd:.2f}")
        if reader.stop_reason is not None:
            print(f"Figure reading stopped early: {reader.stop_reason}; rerun to continue")

    # Indexing right after parsing keeps search in step with the folder just parsed
    unindexed = 0
    parsed_folder_id = find_subfolder_id(
        drive_service, drive_settings.folder_id, parsing_settings.output_folder_name
    )
    if not args.skip_index and parsed_folder_id is not None:
        unindexed = _index_parsed_folder(
            drive_service, parsed_folder_id, parsing_settings.output_folder_name
        )
    if outcomes["failed"]:
        raise SystemExit(f"{outcomes['failed']} paper(s) failed; rerun the same command to retry")
    if unindexed:
        raise SystemExit(
            f"{unindexed} parsed paper(s) could not be indexed; see the warnings above"
        )


def describe_tables() -> None:
    """Describe the tables of parsed papers with Gemini and store them in each parsed.json."""
    parser = argparse.ArgumentParser(description=describe_tables.__doc__)
    parser.add_argument(
        "--parsed-folder",
        default=None,
        help="parsed Drive folder whose papers to describe (default: the configured one)",
    )
    parser.add_argument(
        "--paper-ids",
        nargs="+",
        default=None,
        help="describe only these papers' tables (default: every parsed paper)",
    )
    parser.add_argument(
        "--max-papers",
        type=int,
        default=None,
        help="check at most this many papers, in ID order (default: all)",
    )
    parser.add_argument(
        "--max-gemini-usd",
        type=float,
        default=None,
        help=(
            "stop calling Gemini once this run's estimated cost reaches this "
            "(default: table_description.max_run_usd in configs/base.yaml)"
        ),
    )
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=None,
        help="stop sending tables after this many minutes, so a CI job ends cleanly",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="only count the tables still without a description; no Gemini calls, no writes",
    )
    args = parser.parse_args()
    if args.max_papers is not None and args.max_papers <= 0:
        parser.error("--max-papers must be greater than zero")
    for flag, value in (
        ("--max-gemini-usd", args.max_gemini_usd),
        ("--max-minutes", args.max_minutes),
    ):
        if value is not None and value <= 0:
            parser.error(f"{flag} must be greater than zero")
    _setup_logging()
    _quiet_gemini_logs()

    gcp = load_gcp_settings()
    settings = load_table_description_settings()
    folder_name = args.parsed_folder or load_pdf_parsing_settings().output_folder_name
    drive_service, parsed_folder_id = connect_to_parsed_folder(folder_name)
    # Titles come from the PDFs' Drive descriptions, as for the search index
    titles = list_paper_titles(drive_service, load_drive_connection_settings().folder_id)
    if gcp.credentials_file:
        # Set only after Drive signs in, as in extract-data: Gemini uses ADC
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(gcp.credentials_file)
    prompt = load_prompt(settings.prompt_name)
    runner = build_runner(build_table_describer_agent(settings, prompt))
    try:
        report = run_table_description(
            drive_service,
            parsed_folder_id,
            load_pdf_parsing_settings().index_file_name,
            runner,
            prompt,
            settings,
            paper_ids=args.paper_ids,
            max_papers=args.max_papers,
            max_run_usd=(
                args.max_gemini_usd if args.max_gemini_usd is not None else settings.max_run_usd
            ),
            max_seconds=args.max_minutes * 60 if args.max_minutes is not None else None,
            titles=titles,
            check_only=args.check,
        )
    except ValueError as error:
        parser.error(str(error))
    print(format_description_summary(report, folder_name))
    if report.outcomes["failed"]:
        raise SystemExit(f"{report.outcomes['failed']} paper(s) failed; rerun to retry them")
    missing = report.outcomes["tables_missing"]
    if args.check and (missing or report.outcomes["retired_rows_left"]):
        raise SystemExit(f"Not complete: {missing} table(s) still without a description")


def generate_paper_qa() -> None:
    """Write fine-tuning question-answer pairs from parsed papers with Gemini."""
    parser = argparse.ArgumentParser(description=generate_paper_qa.__doc__)
    parser.add_argument("--paper-ids", nargs="+", default=None, help="only these papers")
    parser.add_argument(
        "--max-papers",
        type=int,
        default=None,
        help="write at most this many papers not done yet, in ID order (default: all)",
    )
    parser.add_argument(
        "--shard",
        default="1/1",
        help="K/N: take every N-th paper starting at the K-th, to split the corpus across "
        "N terminals (default: 1/1, every paper)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="papers sent to Gemini at once (default: paper_qa.max_concurrency)",
    )
    parser.add_argument(
        "--max-gemini-usd",
        type=float,
        default=None,
        help="stop once this run's estimated cost reaches this (default: paper_qa.max_run_usd)",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="default: paper_qa.output_dir")
    parser.add_argument("--parsed-folder", default=None, help="default: the configured one")
    parser.add_argument(
        "--knowledge",
        action="store_true",
        help="ask about each paper's key facts from several angles (settings: knowledge_qa)",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default=None,
        help="only papers in this fine-tuning split (as build-sft-dataset assigns them)",
    )
    args = parser.parse_args()
    shard = _parse_shard(parser, args.shard)
    for flag, value in (
        ("--max-papers", args.max_papers),
        ("--concurrency", args.concurrency),
        ("--max-gemini-usd", args.max_gemini_usd),
    ):
        if value is not None and value <= 0:
            parser.error(f"{flag} must be greater than zero")
    _setup_logging()
    _quiet_gemini_logs()
    # ADK logs a full traceback for every failed call; the run logs one line per paper instead
    logging.getLogger("google_adk").setLevel(logging.CRITICAL)

    gcp = load_gcp_settings()
    settings = load_paper_qa_settings(section_name="knowledge_qa" if args.knowledge else "paper_qa")
    if args.concurrency is not None:
        settings = settings.model_copy(update={"max_concurrency": args.concurrency})
    drive_service, parsed_folder_id = connect_to_parsed_folder(args.parsed_folder)
    titles = list_paper_titles(drive_service, load_drive_connection_settings().folder_id)
    if gcp.credentials_file:
        # Set only after Drive signs in, as in describe-tables: Gemini uses ADC
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(gcp.credentials_file)
    prompt = load_prompt(settings.prompt_name)
    out_dir = args.out_dir or settings.output_dir
    schema = KnowledgeQuestionSet if args.knowledge else PaperQuestionSet
    keep_paper = _in_split(args.split) if args.split is not None else None
    try:
        report = run_paper_qa(
            drive_service,
            parsed_folder_id,
            load_pdf_parsing_settings().index_file_name,
            build_runner(build_paper_qa_agent(settings, prompt, schema)),
            prompt,
            settings,
            out_dir,
            paper_ids=args.paper_ids,
            max_papers=args.max_papers,
            shard=shard,
            max_run_usd=(
                args.max_gemini_usd if args.max_gemini_usd is not None else settings.max_run_usd
            ),
            titles=titles,
            schema=schema,
            keep_paper=keep_paper,
        )
    except ValueError as error:
        parser.error(str(error))
    print(format_paper_qa_summary(report, out_dir))
    if report.outcomes["failed"]:
        raise SystemExit(f"{report.outcomes['failed']} paper(s) failed; rerun to retry them")


def generalize_paper_qa() -> None:
    """Rewrite paper-specific Q&A pairs as general knowledge, without the study's values."""
    parser = argparse.ArgumentParser(description=generalize_paper_qa.__doc__)
    parser.add_argument("--paper-ids", nargs="+", default=None, help="only these papers")
    parser.add_argument(
        "--max-papers", type=int, default=None, help="rewrite at most this many papers not done yet"
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="papers sent to Gemini at once (default: paper_qa_general.max_concurrency)",
    )
    parser.add_argument(
        "--max-gemini-usd",
        type=float,
        default=None,
        help="stop once this run's estimated cost reaches this (default: "
        "paper_qa_general.max_run_usd)",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=None, help="default: paper_qa_general.output_dir"
    )
    args = parser.parse_args()
    for flag, value in (
        ("--max-papers", args.max_papers),
        ("--concurrency", args.concurrency),
        ("--max-gemini-usd", args.max_gemini_usd),
    ):
        if value is not None and value <= 0:
            parser.error(f"{flag} must be greater than zero")
    _setup_logging()
    _quiet_gemini_logs()
    logging.getLogger("google_adk").setLevel(logging.CRITICAL)  # one log line per paper instead

    gcp = load_gcp_settings()
    if gcp.credentials_file:
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(gcp.credentials_file)
    settings = load_paper_qa_general_settings()
    if args.concurrency is not None:
        settings = settings.model_copy(update={"max_concurrency": args.concurrency})
    prompt = load_prompt(settings.prompt_name)
    out_dir = args.out_dir or settings.output_dir
    try:
        report = run_generalize_paper_qa(
            build_runner(build_qa_generalizer_agent(settings, prompt)),
            prompt,
            settings,
            out_dir,
            paper_ids=args.paper_ids,
            max_papers=args.max_papers,
            max_run_usd=(
                args.max_gemini_usd if args.max_gemini_usd is not None else settings.max_run_usd
            ),
        )
    except ValueError as error:
        parser.error(str(error))
    print(format_generalize_summary(report, out_dir))
    if report.outcomes["failed"]:
        raise SystemExit(f"{report.outcomes['failed']} paper(s) failed; rerun to retry them")


def build_sft_dataset() -> None:
    """Turn the Q&A pairs from generate-paper-qa into train/val/test chat examples."""
    parser = argparse.ArgumentParser(description=build_sft_dataset.__doc__)
    parser.add_argument(
        "--out-dir", type=Path, default=None, help="default: sft_dataset.output_dir"
    )
    args = parser.parse_args()
    settings = load_sft_dataset_settings()
    out_dir = args.out_dir or settings.output_dir
    report = run_build_sft_dataset(settings, load_prompt(settings.prompt_name), out_dir)
    print(format_sft_dataset_summary(report, out_dir))


def build_sft_v2_dataset() -> None:
    """Step E of the v2 fine-tuning data: kept answers and small talk as train/val examples."""
    settings = load_sft_v2_dataset_settings()
    train, val, left_out = build_examples(
        read_records(settings.answers_dir),
        read_records(settings.evidence_dir),
        read_records(settings.small_talk_dir),
        load_prompt(settings.prompt_name),
        settings.val_percent,
    )
    write_split(settings.output_dir / "train.jsonl", train)
    write_split(settings.output_dir / "val.jsonl", val)
    print("\n".join(summarize_examples(train, val, left_out)))
    print(f"Examples: {settings.output_dir}")


def train_sft() -> None:
    """Fine-tune the base model with QLoRA on build-sft-dataset's examples (needs a GPU)."""
    # Imported here: the training libraries are only installed with `uv sync --group train`
    from steel_slag_slm.pipelines.train_sft import format_train_sft_summary, run_train_sft

    parser = argparse.ArgumentParser(description=train_sft.__doc__)
    parser.add_argument(
        "--out-dir", type=Path, default=None, help="default: sft_training.output_dir"
    )
    parser.add_argument(
        "--max-steps", type=int, default=None, help="stop after this many steps (a quick check)"
    )
    parser.add_argument(
        "--resume", action="store_true", help="continue from the last checkpoint in --out-dir"
    )
    parser.add_argument(
        "--section", default="sft_training", help="config section: sft_training_v2 for v2"
    )
    args = parser.parse_args()
    _setup_logging()
    settings = load_sft_training_settings(section_name=args.section)
    out_dir = args.out_dir or settings.output_dir
    # A quick check must not overwrite the report's figure
    figure_path = None if args.max_steps else settings.figure_path
    report = run_train_sft(settings, out_dir, figure_path, args.max_steps, args.resume)
    print(format_train_sft_summary(report, out_dir))


def compare_sft() -> None:
    """Answer held-out test questions with the base and fine-tuned models (needs a GPU)."""
    # Imported here: the training libraries are only installed with `uv sync --group train`
    from steel_slag_slm.pipelines.compare_sft import format_compare_summary, run_compare_sft

    parser = argparse.ArgumentParser(description=compare_sft.__doc__)
    parser.add_argument(
        "--out-dir", type=Path, default=None, help="default: sft_comparison.output_dir"
    )
    args = parser.parse_args()
    _setup_logging()
    settings = load_sft_comparison_settings()
    out_dir = args.out_dir or settings.output_dir
    report = run_compare_sft(settings, out_dir)
    print(format_compare_summary(report, out_dir))


def chat_sft() -> None:
    """Ask the fine-tuned model questions in the terminal (needs a GPU)."""
    # Imported here: the training libraries are only installed with `uv sync --group train`
    from steel_slag_slm.pipelines.chat_sft import read_passages, run_chat

    parser = argparse.ArgumentParser(description=chat_sft.__doc__)
    parser.add_argument("question", nargs="?", help="answer this one question and exit")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--base", action="store_true", help="use the model before fine-tuning")
    which.add_argument("--both", action="store_true", help="answer with both, one after the other")
    parser.add_argument(
        "--sources",
        type=Path,
        default=None,
        help="text file of source passages, separated by blank lines; labeled [P1], [P2], ...",
    )
    args = parser.parse_args()
    models = ["finetuned", "base"] if args.both else ["base"] if args.base else ["finetuned"]
    passages = read_passages(args.sources) if args.sources else None
    run_chat(load_sft_comparison_settings(), models, passages, args.question)


def _in_split(split: str) -> Callable[[str], bool]:
    """Return a test for whether a paper ID falls in a fine-tuning split."""
    dataset = load_sft_dataset_settings()
    return lambda paper_id: (
        paper_split(paper_id, dataset.val_percent, dataset.test_percent) == split
    )


def _training_questions(settings: SftEvidenceSettings) -> list[TrainingQuestion]:
    """Step A's questions: from the papers' text, then from their table values."""
    knowledge = read_knowledge_questions(settings.questions_dir)
    return knowledge + read_knowledge_questions(settings.table_questions_dir, "table")


def _missing_keys(settings: SftEvidenceSettings, questions: Sequence[TrainingQuestion]) -> set[str]:
    """The IDs of step B's key_in records whose evidence lacks their key passages."""
    key_passages = {q.id: q.key_passages for q in questions}
    return {
        r["id"]
        for r in read_records(settings.output_dir)
        if r["status"] == "ok"
        and r["variant"] == "key_in"
        and missing_passages(key_passages.get(r["id"], ()), r["evidence"])
    }


def build_table_qa() -> None:
    """Step A of the v2 fine-tuning data, for tables: questions from papers' extracted values."""
    _setup_logging()
    _quiet_gemini_logs()
    parser = argparse.ArgumentParser(description=build_table_qa.__doc__)
    parser.add_argument("--paper-ids", nargs="+", default=None, help="only these papers")
    parser.add_argument("--max-papers", type=int, default=None, help="default: table_qa")
    parser.add_argument(
        "--max-gemini-usd", type=float, default=None, help="default: table_qa.max_run_usd"
    )
    args = parser.parse_args()

    settings = load_table_qa_settings()
    max_usd = args.max_gemini_usd or settings.max_run_usd
    gcp = load_gcp_settings()
    client = build_bigquery_client(gcp.project, gcp.credentials_file)
    dataset_id = f"{gcp.data_project or client.project}.{load_slag_catalogue_settings().dataset}"
    in_train = _in_split("train")
    entries = [
        e
        for e in read_catalogue(client, f"{dataset_id}.{load_slag_catalogue_settings().table}")
        if in_train(e.source_id)
    ]
    papers = paper_order(sorted({e.source_id for e in entries}))
    if args.paper_ids:
        papers = [paper for paper in papers if paper in set(args.paper_ids)]
    print(f"{len(papers)} training papers have catalogue slags")
    model = VertexJsonModel(settings.model, settings.thinking_level)
    prompt = load_prompt(settings.prompt_name)

    def cost() -> float:
        return estimate_cost_usd(model.usage, settings.prices)

    outcomes = run_table_qa(
        papers,
        lambda paper: lookup_slags(
            client, dataset_id, [e for e in entries if e.source_id == paper]
        ),
        lambda tables: write_table_questions(tables, settings.questions_per_paper, model, prompt),
        settings.output_dir,
        args.max_papers or settings.max_papers,
        settings.max_table_chars,
        over_budget=lambda: cost() >= max_usd,
    )
    print("This run:", ", ".join(f"{k} {v}" for k, v in sorted(outcomes.items())))
    print(f"Gemini cost: ${cost():.2f} (cap ${max_usd:.2f})")
    print("\n".join(summarize_table_qa(settings.output_dir)))
    print(f"Questions: {settings.output_dir}")


def build_small_talk() -> None:
    """Small-talk and off-topic examples for fine-tuning: Gemini's messages and replies."""
    _setup_logging()
    _quiet_gemini_logs()
    parser = argparse.ArgumentParser(description=build_small_talk.__doc__)
    parser.add_argument(
        "--max-gemini-usd", type=float, default=None, help="default: sft_small_talk.max_run_usd"
    )
    args = parser.parse_args()

    settings = load_small_talk_settings()
    max_usd = args.max_gemini_usd or settings.max_run_usd
    model = VertexJsonModel(settings.model, settings.thinking_level)
    answer_prompt = load_prompt(settings.answer_prompt_name)
    messages = stored_messages(
        settings.output_dir / "messages.json",
        lambda: write_messages(
            settings.chat_messages,
            settings.off_topic_messages,
            model,
            load_prompt(settings.message_prompt_name),
        ),
    )
    todo = [m for m in with_ids(messages) if m["id"] not in done_ids(settings.output_dir)]
    print(f"{len(messages)} messages: {len(todo)} replies to write")

    def cost() -> float:
        return estimate_cost_usd(model.usage, settings.prices)

    outcomes = run_small_talk(
        todo,
        lambda message, evidence: write_reply(
            message, evidence, model, answer_prompt, settings.temperature
        ),
        settings.output_dir,
        settings.concurrency,
        over_budget=lambda: cost() >= max_usd,
    )
    print("This run:", ", ".join(f"{k} {v}" for k, v in sorted(outcomes.items())))
    print(f"Gemini cost: ${cost():.2f} (cap ${max_usd:.2f})")
    records = read_records(settings.output_dir)
    kept = Counter(r["kind"] for r in records if r["status"] == "kept")
    print(f"{len(records)} replies: " + ", ".join(f"{k} {v} kept" for k, v in sorted(kept.items())))
    for record in records:
        if record["status"] == "dropped":
            print(f"  dropped {record['id']}: {'; '.join(record['problems'])}")
    print(f"Records: {settings.output_dir}")


def build_sft_evidence() -> None:
    """Step B of the v2 fine-tuning data: each training question through the chat's retrieval."""
    _setup_logging()
    parser = argparse.ArgumentParser(description=build_sft_evidence.__doc__)
    parser.add_argument("--paper-ids", nargs="+", default=None, help="only these papers")
    parser.add_argument(
        "--max-papers", type=int, default=None, help="only the first N papers, in ID order"
    )
    parser.add_argument("--concurrency", type=int, default=None, help="questions in flight")
    parser.add_argument(
        "--max-gemini-usd", type=float, default=None, help="default: sft_evidence.max_run_usd"
    )
    parser.add_argument("--parsed-folder", default=None, help="default: the configured one")
    parser.add_argument(
        "--redo-missing-keys",
        action="store_true",
        help="build again the key_in records whose evidence lacks their key passages",
    )
    args = parser.parse_args()

    settings = load_sft_evidence_settings()
    overrides = {"concurrency": args.concurrency, "max_run_usd": args.max_gemini_usd}
    settings = settings.model_copy(update={k: v for k, v in overrides.items() if v is not None})
    in_train = _in_split("train")
    questions = _training_questions(settings)
    questions = [q for q in questions if in_train(q.paper_id)]
    if args.redo_missing_keys:
        removed = remove_records(settings.output_dir, _missing_keys(settings, questions))
        print(f"Removed {removed} records whose evidence lacks their key passages")
    papers = sorted({q.paper_id for q in questions})
    if args.paper_ids:
        papers = [paper for paper in papers if paper in set(args.paper_ids)]
    papers = papers[: args.max_papers]
    done = done_ids(settings.output_dir)
    todo = [q for q in questions if q.paper_id in set(papers) and q.id not in done]
    print(f"{len(papers)} training papers: {len(todo)} questions to do, {len(done)} already done")
    if todo:
        # Slow: loads the search index and the reranker, and connects to Drive and BigQuery
        retrieval = build_retrieval(args.parsed_folder, keep_paper=in_train)
        reader = VertexJsonModel(settings.reader_model, settings.reader_thinking_level)

        def prepare(question: str) -> PreparedEvidence:
            return prepare_evidence(
                question,
                reader,
                retrieval.read_prompt,
                retrieval.columns,
                retrieval.tools,
                retrieval.routing,
                examples=retrieval.examples,
            )

        def cost() -> float:
            return estimate_cost_usd(reader.usage, settings.prices)

        def rank_rows(question: str, rows: Sequence[str]) -> list[int]:
            return rank_texts(question, rows, retrieval.scorer, settings.table_rows_scored)

        outcomes = run_sft_evidence(
            todo,
            prepare,
            lambda query, paper, top_k: retrieval.retriever.search(query, top_k, paper),
            retrieval.routing,
            settings,
            TableFit(settings.max_table_chars, rank_rows),
            over_budget=lambda: cost() >= settings.max_run_usd,
        )
        print("This run:", ", ".join(f"{k} {v}" for k, v in sorted(outcomes.items())))
        print(f"Reader cost: ${cost():.2f} (cap ${settings.max_run_usd:.2f})")
    records = [r for r in read_records(settings.output_dir) if r["paper_id"] in set(papers)]
    print("\n".join(summarize(records)))
    print(f"Records: {settings.output_dir}")


def _parse_shard(parser: argparse.ArgumentParser, text: str) -> tuple[int, int]:
    """Read "K/N" (1 <= K <= N), or stop with a usage error."""
    match = re.fullmatch(r"(\d+)/(\d+)", text.strip())
    if match is None or not 1 <= int(match.group(1)) <= int(match.group(2)):
        parser.error("--shard must look like K/N with 1 <= K <= N, e.g. 2/4")
    return int(match.group(1)), int(match.group(2))


def build_sft_answers() -> None:
    """Step C of the v2 fine-tuning data: Gemini's checked answer to each step B record."""
    _setup_logging()
    parser = argparse.ArgumentParser(description=build_sft_answers.__doc__)
    parser.add_argument("--paper-ids", nargs="+", default=None, help="only these papers")
    parser.add_argument(
        "--max-papers", type=int, default=None, help="only the first N papers, in ID order"
    )
    parser.add_argument("--concurrency", type=int, default=None, help="questions in flight")
    parser.add_argument(
        "--max-gemini-usd", type=float, default=None, help="default: sft_answers.max_run_usd"
    )
    parser.add_argument(
        "--max-answers", type=int, default=None, help="default: sft_answers.max_answers"
    )
    args = parser.parse_args()

    settings = load_sft_answer_settings()
    overrides = {"concurrency": args.concurrency, "max_run_usd": args.max_gemini_usd}
    settings = settings.model_copy(update={k: v for k, v in overrides.items() if v is not None})
    # Questions the reader took for small talk have no evidence to answer from, and key_in
    # records must really hold their key passages (checked again: Japanese quotes once
    # matched anything)
    key_passages = {q.id: q.key_passages for q in _training_questions(load_sft_evidence_settings())}
    evidence = [
        r
        for r in read_records(settings.evidence_dir)
        if r["status"] == "ok"
        and (r["variant"] != "key_in" or not missing_passages(key_passages[r["id"]], r["evidence"]))
    ]
    if not args.paper_ids:  # the cap is on knowledge questions: table questions are all kept
        knowledge = [r for r in evidence if r.get("source", "knowledge") == "knowledge"]
        tables = [r for r in evidence if r.get("source") == "table"]
        evidence = (
            select_records(
                knowledge, args.max_answers or settings.max_answers, settings.always_angles
            )
            + tables
        )
    papers = sorted({r["paper_id"] for r in evidence})
    if args.paper_ids:
        papers = [paper for paper in papers if paper in set(args.paper_ids)]
    papers = papers[: args.max_papers]
    done = done_ids(settings.output_dir)
    todo = [r for r in evidence if r["paper_id"] in set(papers) and r["id"] not in done]
    print(f"{len(papers)} papers: {len(todo)} answers to write, {len(done)} already done")
    if todo:
        writer = VertexJsonModel(settings.writer_model, settings.writer_thinking_level)
        judge = VertexJsonModel(settings.judge_model, settings.judge_thinking_level)
        prompts = AnswerPrompts(
            answer=load_prompt(settings.prompt_name),
            target=load_prompt(settings.target_prompt_name),
            revision=load_prompt(settings.revision_prompt_name),
            judge=load_prompt(settings.judge_prompt_name),
        )

        def cost() -> float:
            return estimate_cost_usd(writer.usage, settings.writer_prices) + estimate_cost_usd(
                judge.usage, settings.judge_prices
            )

        outcomes = run_sft_answers(
            todo,
            lambda question, text: answer_with_checks(
                question, text, writer, judge, prompts, settings.temperature, settings.max_attempts
            ),
            settings,
            over_budget=lambda: cost() >= settings.max_run_usd,
        )
        answered = outcomes["kept"] + outcomes["dropped"]
        print("This run:", ", ".join(f"{k} {v}" for k, v in sorted(outcomes.items())))
        print(
            f"Gemini cost: ${cost():.2f} (cap ${settings.max_run_usd:.2f}), "
            f"${cost() / max(answered, 1):.4f} per answer"
        )
        for name, model in (("writer", writer), ("judge", judge)):
            usage = model.usage  # output includes thinking
            print(
                f"  {name}: {usage.input_tokens / max(answered, 1):,.0f} input "
                f"({usage.cached_tokens / max(usage.input_tokens, 1):.0%} cached) and "
                f"{usage.output_tokens / max(answered, 1):,.0f} output tokens per answer"
            )
    records = [r for r in read_records(settings.output_dir) if r["paper_id"] in set(papers)]
    print("\n".join(summarize_answers(records)))
    print(f"Records: {settings.output_dir}")


def export_parsed() -> None:
    """Export unified Drive parses locally for optional figure reading."""
    parser = argparse.ArgumentParser(description=export_parsed.__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--paper-ids", nargs="+", default=None)
    parser.add_argument("--max-papers", type=int, default=None)
    parser.add_argument("--output-folder", default=None)
    args = parser.parse_args()

    if args.max_papers is not None and args.max_papers <= 0:
        parser.error("--max-papers must be greater than zero")

    _setup_logging()
    settings = load_pdf_parsing_settings()
    if args.output_folder is not None:
        settings = settings.model_copy(update={"output_folder_name": args.output_folder})

    outcomes = run_export_parsed(
        settings,
        *connect_to_parsed_folder(settings.output_folder_name),
        args.out_dir,
        args.paper_ids,
        args.max_papers,
    )
    print("Summary:", dict(outcomes))


def fill_abstracts() -> None:
    """Fill missing abstracts in BigQuery from the first pages of each paper's PDF."""
    parser = argparse.ArgumentParser(description=fill_abstracts.__doc__)
    parser.add_argument(
        "--max-papers",
        type=int,
        default=None,
        help="stop after trying this many papers (default: every paper missing an abstract)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="log the extracted abstracts without writing them to BigQuery",
    )
    args = parser.parse_args()
    _setup_logging()
    _quiet_gemini_logs()

    gcp = load_gcp_settings()
    settings = load_abstract_extraction_settings()
    drive_settings = load_drive_connection_settings()
    drive_service = build_drive_service(
        drive_settings.service_account_file,
        drive_settings.oauth_client_file,
        drive_settings.oauth_token_file,
    )
    if gcp.credentials_file:
        # Gemini signs in through Application Default Credentials. Set only now: on GitHub
        # this variable would otherwise make Drive use the service account instead of the
        # saved login that can see the folder
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(gcp.credentials_file)
    prompt = load_prompt(settings.prompt_name)
    runner = build_runner(build_extractor_agent(settings, prompt))
    outcomes = asyncio.run(
        run_fill_abstracts(
            settings,
            build_bigquery_client(gcp.project, gcp.credentials_file),
            drive_service,
            runner,
            prompt,
            args.max_papers,
            args.dry_run,
        )
    )
    print("Summary:", dict(outcomes))


def _add_parsed_folder_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--parsed-folder",
        default=None,
        help="parsed Drive folder whose search index to use (default: the configured one)",
    )


def extract_data() -> None:
    """Extract workbook data values from parsed papers into the BigQuery sheet tables."""
    parser = argparse.ArgumentParser(description=extract_data.__doc__)
    papers = parser.add_mutually_exclusive_group()
    papers.add_argument(
        "--paper-ids",
        nargs="+",
        default=None,
        help="OpenAlex IDs to (re-)extract (default: every parsed paper not extracted yet)",
    )
    papers.add_argument(
        "--benchmark",
        choices=("dev", "test"),
        default=None,
        help="extract this split of the hand-extracted papers as a new run in the runs"
        " dataset, for judge-extraction; production tables are left alone",
    )
    parser.add_argument(
        "--max-papers",
        type=int,
        default=None,
        help="stop after this many papers (default: no limit)",
    )
    args = parser.parse_args()
    if args.max_papers is not None and args.max_papers <= 0:
        parser.error("--max-papers must be greater than zero")
    if args.benchmark and args.max_papers:
        parser.error("--max-papers can't cap a benchmark run; it must cover the whole split")
    _setup_logging()
    _quiet_gemini_logs()

    gcp = load_gcp_settings()
    settings = load_data_extraction_settings()
    drive_service, parsed_folder_id = connect_to_parsed_folder()
    if gcp.credentials_file:
        # Set only after Drive signs in, as in fill-abstracts: Gemini uses ADC
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(gcp.credentials_file)
    prompt = load_prompt(settings.prompt_name)
    runner = build_runner(build_data_extractor_agent(settings, prompt))
    bq_client = build_bigquery_client(gcp.project, gcp.credentials_file)
    paper_ids, run = args.paper_ids, None
    if args.benchmark:
        settings, run = _start_benchmark_run(bq_client, settings, prompt, args.benchmark)
        paper_ids = list(run.paper_ids)
    outcomes, cost_usd = asyncio.run(
        run_data_extraction(
            settings,
            load_pdf_parsing_settings(),
            bq_client,
            drive_service,
            parsed_folder_id,
            runner,
            prompt,
            paper_ids,
            args.max_papers,
            run.run_id if run else None,
        )
    )
    print("Summary:", dict(outcomes))
    if run:
        set_run_cost(bq_client, f"{gcp.project}.{settings.dataset}", run.run_id, cost_usd)
        print(f"Run {run.run_id} saved. Score it with:")
        print(f"  uv run judge-extraction --run-id {run.run_id}")


def _start_benchmark_run(
    bq_client: bigquery.Client,
    settings: DataExtractionSettings,
    prompt: PromptTemplate,
    split: Literal["dev", "test"],
) -> tuple[DataExtractionSettings, ExtractionRun]:
    """Register a new benchmark run; return settings that write to the runs dataset, and it."""
    judge_settings = load_extraction_judge_settings()
    started_at = datetime.now(UTC)
    run = ExtractionRun(
        run_id=f"{prompt.name}-{split}-{started_at:%Y%m%d-%H%M%S}",
        prompt_name=prompt.name,
        prompt_version=prompt.version,
        model=settings.model,
        split=split,
        paper_ids=tuple(load_benchmark_split(judge_settings.benchmark_file).papers(split)),
    )
    location = load_extraction_tables_settings().location
    ensure_run_tables(bq_client, judge_settings.runs_dataset, location)
    record_run(bq_client, f"{bq_client.project}.{judge_settings.runs_dataset}", run, started_at)
    return settings.model_copy(update={"dataset": judge_settings.runs_dataset}), run


def _parsed_markdown_loader() -> Callable[[str], str | None]:
    """Sign in to Drive and return a function that reads a parsed paper's Markdown."""
    drive_service, parsed_folder_id = connect_to_parsed_folder()
    index = parsed_index.load_index(
        drive_service, parsed_folder_id, load_pdf_parsing_settings().index_file_name
    )

    def load_markdown(paper_id: str) -> str | None:
        entry = index.get(paper_id)
        if not entry or not entry.get("json_file_id"):
            return None
        paper = load_parsed_paper(drive_service, paper_id, str(entry["json_file_id"]))
        return paper.markdown if paper else None

    return load_markdown


def judge_extraction() -> None:
    """Score a benchmark extraction run against the hand-extracted reference workbook."""
    parser = argparse.ArgumentParser(description=judge_extraction.__doc__)
    parser.add_argument("--run-id", required=True, help="printed by extract-data --benchmark")
    parser.add_argument(
        "--adjudicate",
        action="store_true",
        help="also check every extra or mismatched value against the paper's parsed text",
    )
    args = parser.parse_args()
    _setup_logging()
    _quiet_gemini_logs()

    gcp = load_gcp_settings()
    settings = load_extraction_judge_settings()
    load_markdown = _parsed_markdown_loader() if args.adjudicate else None
    if gcp.credentials_file:
        # Set only after Drive signs in, as in extract-data: Gemini uses ADC
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(gcp.credentials_file)
    bq_client = build_bigquery_client(gcp.project, gcp.credentials_file)
    runs_dataset_id = f"{gcp.project}.{settings.runs_dataset}"
    run = read_run(bq_client, runs_dataset_id, args.run_id)
    if run is None:
        raise SystemExit(f"No run {args.run_id} in {runs_dataset_id}")

    prompt = load_prompt(settings.prompt_name)
    reference = read_reference_rows(settings.reference_workbook, run.paper_ids)
    extracted = read_run_rows(bq_client, runs_dataset_id, run.run_id)
    runner = build_runner(build_judge_agent(settings, prompt))
    judging = asyncio.run(judge_run(settings, runner, prompt, run, reference, extracted))
    if load_markdown:
        adjudication_prompt = load_prompt(settings.adjudication_prompt_name)
        adjudicator = build_runner(build_adjudicator_agent(settings, adjudication_prompt))
        asyncio.run(
            adjudicate_run(
                settings, adjudicator, adjudication_prompt, judging, extracted, load_markdown
            )
        )

    judge = (settings.model, prompt.version)
    replace_evaluation(
        bq_client, runs_dataset_id, run.run_id, judge, datetime.now(UTC),
        judging.cells, judging.tables,
    )  # fmt: skip
    report_path = settings.report_dir / f"{run.run_id}.xlsx"
    value_counts = count_values(reference, extracted, run.paper_ids)
    write_report(report_path, run, judge, judging.cells, judging.tables, value_counts)
    print(f"Run {run.run_id}: {run.prompt_name} v{run.prompt_version}, {run.model},"
          f" {run.split} split, {len(run.paper_ids)} papers")  # fmt: skip
    print("Values (numbers and labels, whatever row they are in; no judge involved):")
    print(format_value_summary(value_rows(value_counts)))
    print(f"\nRows and cells, as paired by {judge[0]}:")
    print(format_summary(summary_rows(judging.cells, judging.tables)))
    print(f"Judge cost: ${judging.cost_usd(settings):.4f} | report: {report_path}")
    if judging.unjudged:
        print(f"Not judged (rerun to complete): {', '.join(judging.unjudged)}")
    if judging.unadjudicated:
        print(f"Not adjudicated: {', '.join(judging.unadjudicated)}")


def promote_extraction() -> None:
    """Copy a test-split run into the production tables if it beats the last promoted run."""
    parser = argparse.ArgumentParser(description=promote_extraction.__doc__)
    parser.add_argument(
        "--run-id", required=True, help="a judged extract-data --benchmark test run"
    )
    parser.add_argument("--force", action="store_true", help="promote even if its F1 is not higher")
    args = parser.parse_args()
    _setup_logging()

    gcp = load_gcp_settings()
    settings = load_extraction_judge_settings()
    test_ids = load_benchmark_split(settings.benchmark_file).test
    judge = (settings.model, load_prompt(settings.prompt_name).version)
    production_dataset_id = f"{gcp.project}.{load_data_extraction_settings().dataset}"
    client = build_bigquery_client(gcp.project, gcp.credentials_file)
    try:
        promotion = run_promotion(
            client,
            f"{gcp.project}.{settings.runs_dataset}",
            production_dataset_id,
            args.run_id,
            judge,
            test_ids,
            args.force,
        )
    except PromotionError as error:
        raise SystemExit(str(error)) from error
    print(f"{promotion.run_id}: F1 {_percent(promotion.f1)} on {len(test_ids)} test papers")
    if promotion.champion_id:
        print(f"Last promoted {promotion.champion_id}: F1 {_percent(promotion.champion_f1)}")
    if promotion.promoted:
        print(f"Promoted: its rows replaced those papers' rows in {production_dataset_id}")
        # The catalogue is built from the production chemistry rows, so it must follow them
        _rebuild_slag_catalogue(client)
    else:
        print("Not promoted: F1 is not higher (use --force to promote anyway)")


def build_slag_catalogue() -> None:
    """Rebuild the slag catalogue table from the feedstock-chemistry sheet."""
    argparse.ArgumentParser(description=build_slag_catalogue.__doc__).parse_args()
    _setup_logging()
    gcp = load_gcp_settings()
    _rebuild_slag_catalogue(build_bigquery_client(gcp.project, gcp.credentials_file))


def _rebuild_slag_catalogue(client: bigquery.Client) -> None:
    """Rebuild the slag catalogue and print how many slags it holds and can compare."""
    settings = load_slag_catalogue_settings()
    entries = run_catalogue_build(client, settings, load_slag_reference())
    comparable = sum(entry.is_comparable for entry in entries)
    with_phases = sum(bool(entry.mineral_phases) for entry in entries)
    flagged = sum(bool(entry.flags) for entry in entries)
    print(
        f"Slag catalogue {client.project}.{settings.dataset}.{settings.table}: "
        f"{len(entries)} slags, {comparable} comparable, {with_phases} with phases, "
        f"{flagged} flagged"
    )


def compare_extraction() -> None:
    """Compare the scores of every judged benchmark run in one table and workbook."""
    parser = argparse.ArgumentParser(description=compare_extraction.__doc__)
    parser.add_argument("--split", choices=("dev", "test"), help="show only runs of this split")
    args = parser.parse_args()

    gcp = load_gcp_settings()
    settings = load_extraction_judge_settings()
    judge = (settings.model, load_prompt(settings.prompt_name).version)
    run_rows, sheet_rows = compare_runs(
        build_bigquery_client(gcp.project, gcp.credentials_file),
        f"{gcp.project}.{settings.runs_dataset}",
        judge,
        settings.reference_workbook,
    )
    if args.split:
        run_rows = [row for row in run_rows if row["split"] == args.split]
        sheet_rows = [row for row in sheet_rows if row["split"] == args.split]
    path = settings.report_dir / "runs_comparison.xlsx"
    save_workbook(path, {"Runs": run_rows, "Sheets": sheet_rows})
    print(f"Scores by {judge[0]} (judge prompt v{judge[1]}); compare runs of the same split")
    columns = (("run_id", "run", 40), ("split", "split", 6), ("judged", "judged", 7))
    print("Values (no judge involved):")
    print(format_table(run_rows, (*columns, *VALUE_COLUMNS[3:], ("cost_usd", "cost $", 8))))
    print("\nRows and cells:")
    print(format_table(run_rows, (*columns, *SCORE_COLUMNS)))
    print(f"Per-sheet scores: {path}")


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def build_index() -> None:
    """Embed every parsed paper and save the search index to its parsed Drive folder."""
    parser = argparse.ArgumentParser(description=build_index.__doc__)
    parser.add_argument(
        "--max-papers",
        type=int,
        default=None,
        help="stop after indexing this many papers (default: all unindexed papers)",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="re-chunk and re-embed every paper, for example after a chunking change",
    )
    _add_parsed_folder_argument(parser)
    args = parser.parse_args()
    if args.max_papers is not None and args.max_papers <= 0:
        parser.error("--max-papers must be greater than zero")

    _setup_logging()
    drive_service, parsed_folder_id = connect_to_parsed_folder(args.parsed_folder)
    unindexed = _index_parsed_folder(
        drive_service, parsed_folder_id, args.parsed_folder, args.max_papers, args.rebuild
    )
    if unindexed:
        raise SystemExit(
            f"{unindexed} parsed paper(s) could not be indexed; see the warnings above"
        )


def _index_parsed_folder(
    drive_service: Any,
    parsed_folder_id: str,
    parsed_folder_name: str | None = None,
    max_papers: int | None = None,
    rebuild: bool = False,
) -> int:
    """Update the folder's search index, print its summary and return the papers left out."""
    settings = load_embedding_settings()
    # Titles come from the PDFs' Drive descriptions; tables and the reranker need them
    titles = list_paper_titles(drive_service, load_drive_connection_settings().folder_id)
    outcomes = run_build_index(
        settings,
        load_pdf_parsing_settings(),
        drive_service,
        parsed_folder_id,
        Embedder(settings.model),
        max_papers,
        rebuild,
        titles,
        index_folder_id(drive_service, parsed_folder_name),
        load_token_budget(settings.reranker, settings.table_max_tokens),
    )
    print("Index summary:", dict(outcomes))
    # Papers the parser skipped on purpose are expected; anything else missing counts
    return outcomes["failed"] + outcomes["empty"]


def search_index() -> None:
    """Search the saved index for passages that match a query."""
    parser = argparse.ArgumentParser(description=search_index.__doc__)
    parser.add_argument("query", help="what to look for, in plain language")
    parser.add_argument("--top-k", type=int, default=None, help="how many results to show")
    parser.add_argument(
        "--kind",
        action="append",
        choices=["text", "table", "figure"],
        help="only show this kind of chunk; repeat to allow several",
    )
    _add_parsed_folder_argument(parser)
    args = parser.parse_args()

    _setup_logging()
    settings = load_embedding_settings()
    kinds = cast(set[ChunkKind], set(args.kind)) if args.kind else None
    drive_service, _ = connect_to_parsed_folder(args.parsed_folder)
    hits = run_search(
        settings,
        drive_service,
        index_folder_id(drive_service, args.parsed_folder),
        Embedder(settings.model),
        CrossEncoderScorer(settings.reranker),
        args.query,
        args.top_k,
        kinds,
    )
    titles = list_paper_titles(drive_service, load_drive_connection_settings().folder_id)
    for rank, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        title = titles.get(chunk.paper_id) or "(title unknown)"
        pages = f" · pages {', '.join(str(page) for page in chunk.pages)}" if chunk.pages else ""
        print(f"{rank}. [{hit.score:.3f}] {chunk.paper_id} · {title}")
        print(f"   {chunk.kind} · {chunk.section}{pages}")
        print(textwrap.fill(chunk.text, width=100, initial_indent="   ", subsequent_indent="   "))
        print()


def evaluate_retrieval() -> None:
    """Score retrieval against a fixed test set (default configs/retrieval_eval.yaml).

    With --papers-dir the test set's own papers are indexed in memory from local parsed.json
    files; otherwise the parsed folder's saved index in Drive is searched.
    """
    parser = argparse.ArgumentParser(description=evaluate_retrieval.__doc__)
    parser.add_argument(
        "--eval-set",
        type=Path,
        default=RETRIEVAL_EVAL_PATH,
        help="test set YAML, e.g. configs/retrieval_eval_heldout.yaml",
    )
    parser.add_argument(
        "--papers-dir",
        type=Path,
        default=None,
        help="folder of <paper id>.json files; search only the papers the test set lists",
    )
    parser.add_argument(
        "--titles",
        type=Path,
        default=None,
        help="JSON file mapping paper IDs to titles, used with --papers-dir",
    )
    _add_parsed_folder_argument(parser)
    args = parser.parse_args()
    _setup_logging()
    settings = load_embedding_settings()
    encoder = Embedder(settings.model)
    scorer = CrossEncoderScorer(settings.reranker)
    if args.papers_dir is not None:
        titles = json.loads(args.titles.read_text(encoding="utf-8")) if args.titles else {}
        eval_set, report = run_corpus_eval(
            args.eval_set,
            args.papers_dir,
            titles,
            settings,
            encoder,
            scorer,
            load_token_budget(settings.reranker, settings.table_max_tokens),
        )
    else:
        eval_set = load_retrieval_eval_set(args.eval_set)
        drive_service, _ = connect_to_parsed_folder(args.parsed_folder)
        index_id = index_folder_id(drive_service, args.parsed_folder)
        store = load_store(drive_service, index_id, settings.model, encoder.dimension)
        retriever = TwoStageRetriever(
            store, encoder, scorer, settings.query_prefix, settings.top_papers, settings.candidates
        )
        report = run_retrieval_eval(eval_set, retriever, store)
    print(format_retrieval_report(eval_set, report))


def extract_figures() -> None:
    """Extract the figures of local PDFs into PNGs plus a figures.json per paper."""
    settings = load_figure_extraction_settings()
    parser = argparse.ArgumentParser(description=extract_figures.__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="PDF files or folders of PDFs")
    parser.add_argument(
        "--paper-ids",
        nargs="+",
        default=None,
        help="only these papers, by OpenAlex ID (PDFs named e.g. W2114885577.pdf)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=settings.output_dir,
        help=f"where each paper's folder is written (default: {settings.output_dir})",
    )
    args = parser.parse_args()
    try:
        pdf_paths = select_papers(collect_pdf_paths(args.paths), args.paper_ids)
    except PapersNotFoundError as error:
        parser.error(str(error))
    if not pdf_paths:
        parser.error("no PDF files found in the given paths")

    _setup_logging()
    outcomes = run_figure_extraction(pdf_paths, args.out_dir, build_figure_converter(), settings)
    print("Summary:", dict(outcomes))
    print(f"Figures written to {args.out_dir}")


def read_figures() -> None:
    """Read extracted figures with Gemini, check each reading, and report what it cost."""
    extraction = load_figure_extraction_settings()
    parser = argparse.ArgumentParser(description=read_figures.__doc__)
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=extraction.output_dir,
        help=(
            f"local output from export-parsed or extract-figures (default: {extraction.output_dir})"
        ),
    )
    parser.add_argument(
        "--paper-ids",
        nargs="+",
        default=None,
        help="only these papers, by OpenAlex ID (default: every extracted paper)",
    )
    parser.add_argument(
        "--max-papers", type=int, default=None, help="read only this many papers (default: all)"
    )
    parser.add_argument(
        "--project-papers",
        type=int,
        default=2000,
        help="number of papers to project the full-corpus cost for (default: 2000)",
    )
    args = parser.parse_args()
    try:
        paper_dirs = list_paper_dirs(args.figures_dir, args.max_papers, args.paper_ids)
    except PapersNotFoundError as error:
        parser.error(f"{error}; run export-parsed or extract-figures first")
    if not paper_dirs:
        parser.error(
            f"no parsed.json or figures.json found under {args.figures_dir}; "
            "run export-parsed or extract-figures first"
        )

    _setup_logging()
    _quiet_gemini_logs()
    load_gcp_settings()  # checks GOOGLE_CLOUD_PROJECT / GOOGLE_CLOUD_LOCATION, selects Vertex AI
    settings = load_figure_reading_settings()
    prompt = load_prompt(settings.prompt_name)
    runner = build_runner(build_figure_reader_agent(settings, prompt))
    results = asyncio.run(run_figure_reading(paper_dirs, runner, prompt, settings))

    cost = summarize_costs(results)
    checks = total_checks([result.check for result in results if result.check])
    lines = [
        f"Read {cost.figures_read} figures ({cost.figures_failed} failed) "
        f"from {cost.papers} papers with {settings.model}",
        f"Cost: total ${cost.total_usd:.4f} | per figure ${cost.mean_per_figure_usd:.4f} "
        f"(min ${cost.min_per_figure_usd:.4f}, max ${cost.max_per_figure_usd:.4f}) | "
        f"per paper ${cost.mean_per_paper_usd:.4f}",
        *(
            f"  {kind}: ${mean:.4f} per figure"
            for kind, mean in sorted(cost.mean_per_type_usd.items())
        ),
        f"Projected for {args.project_papers} papers: "
        f"${cost.mean_per_paper_usd * args.project_papers:.2f}",
    ]
    print("\n" + "\n".join(lines))
    print(
        f"Checks: {checks.labels_unsupported} of {checks.labels_checked} labels not in the PDF "
        f"text ({checks.figures_with_pdf_text} figures had text to check); "
        f"{checks.values_out_of_range} of {checks.values_checked} values outside their axes; "
        f"{checks.rows_malformed} rows with missing cells"
    )
    print(f"Each reading is saved beside its source image under {args.figures_dir}")


def ask() -> None:
    """Read a question, run the tools it needs, print the evidence and stream the answer."""
    parser = argparse.ArgumentParser(description=ask.__doc__)
    parser.add_argument("question", help="the user's message, in plain language")
    parser.add_argument(
        "--profile", type=Path, help="JSON file with the user's slag (type, oxides, phases)"
    )
    parser.add_argument(
        "--reader-model", help="gateway model name; default: llm_gateway.reader_model"
    )
    parser.add_argument(
        "--answer-model", help="gateway model name; default: llm_gateway.answer_model"
    )
    parser.add_argument("--no-answer", action="store_true", help="stop after printing the evidence")
    _add_parsed_folder_argument(parser)
    args = parser.parse_args()

    _setup_logging()
    profile = (
        SlagProfile.model_validate_json(args.profile.read_text(encoding="utf-8"))
        if args.profile
        else None
    )
    assistant = build_assistant(args.parsed_folder, args.reader_model, args.answer_model)
    prepared = assistant.prepare(args.question, profile)
    print("FORM\n" + prepared.form.model_dump_json(indent=2))
    print("TOOLS: " + (", ".join(call.tool for call in prepared.plan.calls) or "none"))
    print("\nEVIDENCE\n" + prepared.evidence)
    if not args.no_answer:
        print("\nANSWER")
        _print_answer(
            args.question,
            prepared.evidence,
            assistant.writer,
            assistant.answer_prompt,
            assistant.answer_settings,
            args.answer_model or load_llm_gateway_settings().answer_model,
        )


def answer() -> None:
    """Answer a question from a saved evidence text, to compare answer models."""
    parser = argparse.ArgumentParser(description=answer.__doc__)
    parser.add_argument("question", help="the question the evidence was prepared for")
    parser.add_argument(
        "--evidence", type=Path, required=True, help="text file with the evidence (from ask)"
    )
    parser.add_argument(
        "--model", help="gateway model name; default: llm_gateway.answer_model in base.yaml"
    )
    args = parser.parse_args()
    if not args.evidence.is_file():
        parser.error(f"{args.evidence} does not exist")

    gateway = load_llm_gateway_settings()
    model = args.model or gateway.answer_model
    if model not in gateway.models:
        parser.error(f"--model must be one of: {', '.join(gateway.models)}")
    settings = load_answer_settings()
    evidence = args.evidence.read_text(encoding="utf-8")
    _print_answer(
        args.question,
        evidence,
        GatewayClient(gateway, model),
        load_prompt(settings.prompt_name),
        settings,
        model,
    )


def _print_answer(
    question: str,
    evidence: str,
    writer: TextModel,
    prompt: PromptTemplate,
    settings: AnswerSettings,
    model: str,
) -> None:
    """Stream the answer to stdout, then list any labels it cites that the evidence lacks."""
    pieces = []
    for piece in write_answer(question, evidence, writer, prompt, settings):
        if piece.is_thinking:
            continue  # the CLI shows only the answer
        print(piece.text, end="", flush=True)
        pieces.append(piece.text)
    unknown = unknown_citations("".join(pieces), evidence)
    print(f"\n\n[{model}] Unknown citations: {', '.join(unknown) or 'none'}")
