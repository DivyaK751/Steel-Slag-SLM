"""Build everything the chat needs once (models, index, tools), shared by the CLI and the API."""

from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import cache

from steel_slag_slm.agents.answer_citations import PaperCitations
from steel_slag_slm.agents.answer_writer import TextModel
from steel_slag_slm.agents.form_examples import ExamplePicker, load_examples
from steel_slag_slm.agents.question_form import FormColumn, QuestionForm
from steel_slag_slm.agents.router import RouteTools
from steel_slag_slm.config import (
    AnswerSettings,
    QuestionRoutingSettings,
    load_answer_settings,
    load_embedding_settings,
    load_gcp_settings,
    load_llm_gateway_settings,
    load_papers_table,
    load_question_routing_settings,
    load_similar_slag_settings,
    load_slag_catalogue_settings,
    load_slag_reference,
)
from steel_slag_slm.data.embedding_store import load_store
from steel_slag_slm.data.knowledge_sources import (
    describe_tables,
    read_source_papers,
    read_table_rows,
)
from steel_slag_slm.data.paper_registry import build_bigquery_client, read_citations
from steel_slag_slm.llm.gateway import (
    GatewayClient,
    GatewayEncoder,
    GatewayReranker,
    JsonModel,
    connect,
)
from steel_slag_slm.llm.prompts import PromptTemplate, load_prompt
from steel_slag_slm.pipelines.drive_folders import connect_to_parsed_folder, index_folder_id
from steel_slag_slm.pipelines.prepare_evidence import (
    PreparedEvidence,
    build_route_tools,
    load_form_columns,
    prepare_steps,
)
from steel_slag_slm.rag.retrieval import TwoStageRetriever
from steel_slag_slm.rag.similar_slags import SlagProfile
from steel_slag_slm.rag.slag_lookup import LOOKUP_SHEETS
from steel_slag_slm.schemas import (
    KnowledgeStats,
    PaperCitation,
    SourcePaper,
    SourceRowPage,
    SourceTable,
)

# Builds the client for one gateway model, with thinking on or off
ModelConnector = Callable[[str, bool], GatewayClient]


@dataclass(frozen=True, slots=True)
class ModelChoice:
    """The models one chat message uses, by gateway name, as the user picked them."""

    reader_model: str
    answer_model: str
    thinking: bool = False  # only models with a thinking_request can switch it


@dataclass(frozen=True, slots=True)
class SourceReaders:
    """Read the tables and papers the assistant searches, for the knowledge sources page."""

    tables: Callable[[], list[SourceTable]]
    papers: Callable[[], list[SourcePaper]]
    # One page of a table's rows, by table_id: (table_id, offset, limit)
    rows: Callable[[str, int, int], SourceRowPage]


@dataclass(frozen=True, slots=True)
class Assistant:
    """The parts that answer a chat message, built once and reused for every message."""

    reader: JsonModel  # reads a message into a form
    read_prompt: PromptTemplate
    columns: list[FormColumn]
    tools: RouteTools
    routing: QuestionRoutingSettings
    examples: ExamplePicker | None
    writer: TextModel  # writes the answer from the evidence
    answer_prompt: PromptTemplate
    answer_settings: AnswerSettings
    paper_citations: PaperCitations  # title, authors, year and DOI of papers, by OpenAlex id
    connect_model: ModelConnector
    stats: KnowledgeStats | None = None  # the papers and tables searched, for the chat header
    sources: SourceReaders | None = None  # the same papers and tables, listed one by one

    def with_models(self, choice: ModelChoice) -> "Assistant":
        """This assistant reading and writing with the chosen models; the rest is shared."""
        return replace(
            self,
            reader=self.connect_model(choice.reader_model, choice.thinking),
            writer=self.connect_model(choice.answer_model, choice.thinking),
        )

    def prepare(
        self,
        message: str,
        profile: SlagProfile | None = None,
        previous: QuestionForm | None = None,
    ) -> PreparedEvidence:
        """Read the message, run the tools it needs and package their results as evidence."""
        *_, prepared = self.prepare_steps(message, profile, previous)
        return prepared

    def prepare_steps(
        self,
        message: str,
        profile: SlagProfile | None = None,
        previous: QuestionForm | None = None,
    ) -> Iterator[PreparedEvidence]:
        """prepare() step by step, as prepare_steps in pipelines/prepare_evidence.py."""
        return prepare_steps(
            message,
            self.reader,
            self.read_prompt,
            self.columns,
            self.tools,
            self.routing,
            profile,
            previous,
            self.examples,
            self.paper_citations,
        )


def build_assistant(
    parsed_folder: str | None = None,
    reader_model: str | None = None,
    answer_model: str | None = None,
) -> Assistant:
    """Connect to Drive and BigQuery and load the search index (slow: once).

    It never calls the gateway, so the API starts even while the gateway is down; the models
    are first called when a message arrives.

    Model names left as None use llm_gateway.reader_model / answer_model in base.yaml.
    """
    routing = load_question_routing_settings()
    embedding = load_embedding_settings()
    gateway = load_llm_gateway_settings()
    answer_settings = load_answer_settings()

    sdk = connect(gateway)  # one connection pool for every model the chat switches to
    drive_service, _ = connect_to_parsed_folder(parsed_folder)
    # The vector length comes from the saved index, not from an embedding call
    store = load_store(
        drive_service, index_folder_id(drive_service, parsed_folder), embedding.model, None
    )
    encoder = GatewayEncoder(gateway, embedding.gateway_model, sdk, store.dimension)
    retriever = TwoStageRetriever(
        store,
        encoder,
        GatewayReranker(gateway, embedding.reranker),
        embedding.query_prefix,
        embedding.top_papers,
        embedding.candidates,
    )
    gcp = load_gcp_settings()
    client = build_bigquery_client(gcp.project, gcp.credentials_file)
    catalogue_settings = load_slag_catalogue_settings()
    # Queries run and bill in gcp.project; the tables may sit in the team's data project
    data_project = gcp.data_project or client.project
    tools = build_route_tools(
        client,
        catalogue_settings,
        load_similar_slag_settings(),
        load_slag_reference(),
        lambda query, top_k: retriever.search(query, top_k),
        data_project,
    )
    papers_table = load_papers_table()

    def connect_model(model: str, thinking: bool) -> GatewayClient:
        return GatewayClient(gateway, model, sdk, thinking)

    def paper_citations(paper_ids: Sequence[str]) -> dict[str, PaperCitation]:
        return read_citations(client, papers_table, paper_ids) if paper_ids else {}

    passages_by_paper = Counter(chunk.paper_id for chunk in store.chunks)
    # Read on the first visit to the sources page rather than at startup, then kept until the
    # API restarts, as the search index already is
    sources = SourceReaders(
        tables=cache(
            lambda: describe_tables(
                client, f"{data_project}.{catalogue_settings.dataset}", LOOKUP_SHEETS
            )
        ),
        papers=cache(lambda: read_source_papers(client, papers_table, passages_by_paper)),
        rows=lambda table_id, offset, limit: read_table_rows(client, table_id, offset, limit),
    )

    return Assistant(
        reader=connect_model(reader_model or gateway.reader_model, False),
        read_prompt=load_prompt(routing.prompt_name),
        columns=load_form_columns(
            client, f"{data_project}.{catalogue_settings.dataset}", routing.max_listed_values
        ),
        tools=tools,
        routing=routing,
        examples=ExamplePicker(load_examples(routing.examples_name), routing.examples_k, encoder),
        writer=connect_model(answer_model or gateway.answer_model, False),
        answer_prompt=load_prompt(answer_settings.prompt_name),
        answer_settings=answer_settings,
        paper_citations=paper_citations,
        connect_model=connect_model,
        stats=KnowledgeStats(
            papers=len(passages_by_paper),
            passages=store.size,
            tables=len(LOOKUP_SHEETS),
        ),
        sources=sources,
    )
