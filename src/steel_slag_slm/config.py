"""Load configs/base.yaml and .env into one typed settings object."""

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"
BASE_CONFIG_PATH = CONFIGS_DIR / "base.yaml"
RETRIEVAL_EVAL_PATH = CONFIGS_DIR / "retrieval_eval.yaml"
SLAG_REFERENCE_PATH = CONFIGS_DIR / "slag_reference.yaml"
# Kept outside the repo so a personal Google login can never be committed
DEFAULT_GOOGLE_TOKEN_PATH = Path.home() / ".config" / "steel_slag_slm" / "google_token.json"


class FetchSettings(BaseModel):
    """How to search OpenAlex and when to stop spending the daily budget."""

    queries: list[str]
    search_filter: str
    sort: str
    per_page: int
    pages_per_discovery: int
    request_timeout_s: float
    min_budget_usd: float


class RelevanceRules(BaseModel):
    """Term lists that decide which papers are worth extracting."""

    slag_terms: list[str]
    include_terms: list[str]
    include_title_terms: list[str]
    exclude_title_terms: list[str]
    other_slag_title_terms: list[str]


class DriveSettings(BaseModel):
    """Layout of the shared Drive folder."""

    rejected_subfolder_name: str
    no_pdf_list_name: str
    queue_list_name: str
    search_progress_name: str
    no_new_papers_name: str


class DriveConnectionSettings(BaseModel):
    """Credentials and source folder used to connect to Google Drive."""

    folder_id: str
    service_account_file: Path | None = None
    oauth_client_file: Path | None = None
    oauth_token_file: Path = DEFAULT_GOOGLE_TOKEN_PATH


class RegistrySettings(BaseModel):
    """Where the BigQuery table listing every paper in the Drive folder lives."""

    dataset: str
    table: str
    location: str


class ExtractionTablesSettings(BaseModel):
    """Where the tables holding data extracted from papers (one per workbook sheet) live."""

    dataset: str
    location: str
    export_dir: Path  # where export-extraction saves its workbooks


class PdfParsingSettings(BaseModel):
    """Where PDF parsing reads paper rows and stores its Drive outputs."""

    source_table: str
    relevant_labels: list[str] | None = None  # screening labels to parse; None parses every row
    output_folder_name: str
    index_file_name: str
    torch_threads_per_worker: int = 2  # with several workers, more threads each only slow them


class EmbeddingSettings(BaseModel):
    """How parsed papers are chunked, embedded and stored in Drive."""

    model: str
    query_prefix: str
    chunk_max_chars: int
    table_max_chars: int
    table_max_tokens: int = Field(gt=0)  # reranker tokens a table chunk's text may hold
    papers_per_save: int
    top_k: int
    # Folder in the shared Drive folder that holds one search index per parsed folder, so
    # anyone with access to the project folder can build and update an index
    index_folder_name: str
    reranker: str  # cross-encoder that orders the passages of the papers search found
    top_papers: int  # papers whose chunks are all reranked
    candidates: int  # chunks each first-stage ranking (embedding, keywords) contributes


class EvidenceSpan(BaseModel):
    """A passage that answers a test question, identified by copied text or by its label."""

    paper_id: str
    kind: Literal["text", "table", "figure"]
    text: str = ""  # matched inside chunk text, ignoring case and spacing
    # A table or figure label such as "Table 4" or "Fig. 3"; matched against the chunk's caption
    location: str = ""
    grade: Literal[1, 2] = 2  # 2 answers the question directly, 1 answers it in part

    @model_validator(mode="after")
    def _needs_text_or_location(self) -> "EvidenceSpan":
        if not self.text.strip() and not self.location.strip():
            raise ValueError("evidence needs text or a location")
        return self


class EvalQuestion(BaseModel):
    """One fixed test question and every passage known to answer it."""

    id: str
    query: str
    evidence: list[EvidenceSpan] = Field(min_length=1)
    # The answer as printed, e.g. "10.6"; any chunk of the evidence paper containing one of
    # these counts as reaching the answer. Empty means the evidence itself is the answer.
    answer: list[str] = Field(default_factory=list)


class RetrievalEvalSet(BaseModel):
    """The fixed set of questions used to score retrieval."""

    depth: int  # how many results to retrieve per question; the largest K that is reported
    questions: list[EvalQuestion]
    paper_id: str | None = None  # when set, search only this paper's chunks
    # A file next to the test set listing the papers to search, one ID per line; the test then
    # searches only those, so scores stay comparable however large the full index grows
    corpus: str | None = None


class GcpSettings(BaseModel):
    """The Google Cloud project and region that Vertex AI and BigQuery calls are billed to."""

    project: str
    location: str
    # Unattended runs only; locally BigQuery uses `gcloud auth application-default login`
    credentials_file: Path | None = None
    # Project holding the team's tables when queries run (and bill) in another project;
    # None: the tables are in `project`
    data_project: str | None = None


class ModelPrices(BaseModel):
    """What one million tokens cost, to estimate the price of a run."""

    input_usd_per_million: float
    output_usd_per_million: float
    # Input a provider served from its cache (Vertex: a repeated prompt start); None bills it
    # at the input rate
    cached_input_usd_per_million: float | None = None


class AgentSettings(BaseModel):
    """Model settings shared by every agent: the `llm:` defaults plus the agent's overrides."""

    model: str
    temperature: float
    # Gemini's reasoning depth (minimal, low, medium, high); None keeps the model's default.
    # Thinking tokens are billed as output, so lower levels cut cost on simple tasks
    thinking_level: Literal["minimal", "low", "medium", "high"] | None = None


class ScreeningSettings(AgentSettings):
    """How the relevance-screening agent reads and fills the BigQuery papers table."""

    prompt_name: str
    batch_size: int
    max_concurrency: int
    papers_table: str  # fully qualified: project.dataset.table


class AbstractExtractionSettings(AgentSettings):
    """How the abstract-extraction agent fills missing abstracts from a paper's first pages."""

    prompt_name: str
    max_pages: int
    batch_size: int
    max_concurrency: int
    call_timeout_s: float
    papers_table: str  # fully qualified: project.dataset.table


class FigureExtractionSettings(BaseModel):
    """How figures are found, cleaned up and rendered from parsed PDFs."""

    output_dir: Path
    render_dpi: int
    caption_max_gap_pt: float
    min_side_pt: float
    min_split_height_pt: float
    drop_types: list[str]
    min_uncaptioned_side_pt: float


class FigureReadingSettings(AgentSettings):
    """How the figure-reading agent describes extracted figures and what its tokens cost."""

    prompt_name: str
    max_concurrency: int
    call_timeout_s: float
    prices: ModelPrices
    # parse-pdfs stops calling Gemini once a run's estimated cost reaches this; None = no cap
    max_run_usd: float | None = None


class TableDescriptionSettings(AgentSettings):
    """How the table-describing agent explains parsed tables and what its tokens cost."""

    prompt_name: str
    max_concurrency: int
    call_timeout_s: float
    prices: ModelPrices
    # Characters of the paper's own text sent with each table to explain its codes and symbols
    context_max_chars: int = Field(gt=0)
    # describe-tables stops calling Gemini once a run's estimated cost reaches this; None = no cap
    max_run_usd: float | None = None


class PaperQaSettings(AgentSettings):
    """How Gemini writes question-answer pairs from parsed papers for fine-tuning."""

    prompt_name: str
    # Papers sent to Gemini at once; each call takes a whole paper
    max_concurrency: int = Field(gt=0)
    call_timeout_s: float = Field(gt=0)
    prices: ModelPrices
    max_questions: int = Field(gt=0)  # the most pairs asked for per paper
    # A paper's text is cut after this many characters, to cap a call's cost
    max_paper_chars: int = Field(gt=0)
    output_dir: Path  # one JSON file per paper, so a rerun skips papers already done
    # generate-paper-qa stops calling Gemini once a run's estimated cost reaches this
    max_run_usd: float | None = None


class PaperQaGeneralSettings(AgentSettings):
    """How Gemini rewrites paper-specific Q&A pairs as general knowledge."""

    prompt_name: str
    max_concurrency: int = Field(gt=0)  # papers sent at once; each call holds one paper's pairs
    call_timeout_s: float = Field(gt=0)
    prices: ModelPrices
    qa_dir: Path  # paper_qa.output_dir, read only
    output_dir: Path  # one JSON file of rewrites per paper
    max_run_usd: float | None = None


class SftEvidenceSettings(BaseModel):
    """Step B of the v2 fine-tuning data: training questions through the chat's retrieval."""

    questions_dir: Path  # knowledge_qa.output_dir: one JSON file of questions per paper
    table_questions_dir: Path  # table_qa.output_dir: the same layout, from table values
    output_dir: Path  # one JSONL file of evidence records per paper
    # Questions whose own paper is removed from the evidence, to teach "not covered" answers
    paper_out_percent: int = Field(ge=0, le=100)
    # The fine-tuned model's evidence, as it is served: its longest text, the longest table
    # text in it, and how many table rows the reranker orders (BM25 picks them)
    evidence_max_chars: int = Field(gt=0)
    max_table_chars: int = Field(gt=0)
    table_rows_scored: int = Field(gt=0)
    concurrency: int = Field(ge=1)  # questions in flight: reader calls wait on the network
    reader_model: str  # Gemini on Vertex, billed to GOOGLE_CLOUD_PROJECT (no gateway needed)
    reader_thinking_level: str | None = None
    max_run_usd: float = Field(gt=0)  # stops sending questions once the reader cost reaches it
    prices: ModelPrices


class TableQaSettings(BaseModel):
    """Step A of the v2 fine-tuning data, for tables: questions from papers' extracted values."""

    output_dir: Path  # one JSON file of questions per paper, as knowledge_qa writes them
    prompt_name: str
    model: str  # Gemini on Vertex, billed to GOOGLE_CLOUD_PROJECT
    thinking_level: str | None = None
    questions_per_paper: int = Field(gt=0)
    max_papers: int = Field(gt=0)  # papers written per run, in a fixed pseudo-random order
    max_table_chars: int = Field(gt=0)  # a paper's table text shown to Gemini, cut at a line
    max_run_usd: float = Field(gt=0)
    prices: ModelPrices


class SmallTalkSettings(BaseModel):
    """Small-talk and off-topic examples: Gemini's messages and the chat's short replies."""

    output_dir: Path  # messages.json and small_talk.jsonl
    message_prompt_name: str
    answer_prompt_name: str  # answer_question_slm: the fine-tuned model's prompt
    model: str  # Gemini on Vertex, billed to GOOGLE_CLOUD_PROJECT
    thinking_level: str | None = None
    temperature: float = Field(ge=0, le=2)
    chat_messages: int = Field(gt=0)
    off_topic_messages: int = Field(gt=0)
    concurrency: int = Field(ge=1)
    max_run_usd: float = Field(gt=0)
    prices: ModelPrices


class SftAnswerSettings(BaseModel):
    """Step C of the v2 fine-tuning data: Gemini's checked answers to step B's evidence."""

    evidence_dir: Path  # sft_evidence.output_dir, read only
    output_dir: Path  # one JSONL file of answer records per paper
    prompt_name: str  # answer_question_slm: the fine-tuned model's own prompt
    target_prompt_name: str  # added to the system message while Gemini writes
    revision_prompt_name: str  # asks for a rewrite that fixes the problems found
    judge_prompt_name: str
    writer_model: str  # Gemini on Vertex, billed to GOOGLE_CLOUD_PROJECT
    writer_thinking_level: str | None = None
    temperature: float = Field(ge=0, le=2)
    judge_model: str
    judge_thinking_level: str | None = None
    max_attempts: int = Field(ge=1)  # the first answer plus rewrites
    # Questions answered at most (None: all), chosen by select_records; angles listed in
    # always_angles are all kept, since they are rare
    max_answers: int | None = Field(default=None, gt=0)
    always_angles: list[str] = Field(default_factory=list)
    concurrency: int = Field(ge=1)  # questions in flight
    max_run_usd: float = Field(gt=0)  # stops sending questions once the cost reaches it
    writer_prices: ModelPrices
    judge_prices: ModelPrices


class SftDatasetSettings(BaseModel):
    """How the Q&A pairs written from papers become chat examples for fine-tuning."""

    qa_dir: Path  # paper_qa.output_dir: one JSON file of pairs per paper
    general_dir: Path  # paper_qa_general.output_dir: the rewrites of paper-specific pairs
    output_dir: Path  # train.jsonl, val.jsonl and test.jsonl go here
    prompt_name: str  # system message and the layout of the sources in the user message
    # Papers (not pairs) held out, so val and test questions come from unseen papers
    val_percent: int = Field(ge=0, le=50)
    test_percent: int = Field(ge=0, le=50)
    # Other questions of the same paper whose evidence is mixed into a grounded example's
    # sources, so the model must pick the passages that answer the question
    distractor_questions: int = Field(ge=0)
    # Refusal examples added per grounded example: the question with another paper's passages
    refusal_fraction: float = Field(ge=0, lt=1)
    seed: int  # fixes which distractors and refusals are drawn, so a rebuild is identical


class SftV2DatasetSettings(BaseModel):
    """Step E of the v2 fine-tuning data: kept answers and small talk as chat examples."""

    evidence_dir: Path  # sft_evidence.output_dir: each question's evidence
    answers_dir: Path  # sft_answers.output_dir
    small_talk_dir: Path  # sft_small_talk.output_dir
    output_dir: Path  # train.jsonl and val.jsonl
    prompt_name: str  # answer_question_slm: the served model gets it word for word
    val_percent: int = Field(ge=0, le=50)  # papers held out for val loss


class SftTrainingSettings(BaseModel):
    """How the base model is fine-tuned with QLoRA on the chat examples."""

    base_model: str  # Hugging Face model id
    data_dir: Path  # sft_dataset.output_dir: train.jsonl and val.jsonl
    output_dir: Path  # checkpoints, the final adapter, the loss log and plot
    figure_path: Path  # a copy of the loss plot
    max_length: int = Field(gt=0)  # tokens; longer examples are left out, never cut
    lora_rank: int = Field(gt=0)
    lora_alpha: int = Field(gt=0)
    lora_dropout: float = Field(ge=0, lt=1)
    target_modules: list[str]
    learning_rate: float = Field(gt=0)
    epochs: float = Field(gt=0)
    batch_size: int = Field(gt=0)  # examples per forward pass
    gradient_accumulation: int = Field(gt=0)  # forward passes per optimizer step
    warmup_fraction: float = Field(ge=0, lt=1)
    eval_steps: int = Field(gt=0)
    logging_steps: int = Field(gt=0)
    seed: int


class SftComparisonSettings(BaseModel):
    """Which test questions the base and fine-tuned models answer, and how."""

    base_model: str  # Hugging Face model id, the one the adapter was trained on
    adapter_dir: Path  # train-sft's <output_dir>/adapter
    test_path: Path  # build-sft-dataset's test.jsonl
    output_dir: Path  # answers.jsonl and comparison.md
    questions_per_kind: dict[str, int]  # e.g. {"grounded": 22, "refusal": 8}
    max_new_tokens: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    seed: int  # fixes which questions are drawn


class TokenPrices(BaseModel):
    """List prices of one Gemini model, in US$ per million tokens."""

    input: float
    cached_input: float
    output: float  # thinking tokens are billed at this rate too


class DataExtractionSettings(AgentSettings):
    """How the data-extraction agent reads parsed papers and fills the sheet tables."""

    prompt_name: str
    part_prompt_name: str  # appended per part when a paper is extracted in parts
    max_concurrency: int
    call_timeout_s: float  # per Gemini call; a paper takes one call per part
    dataset: str  # holds one table per workbook sheet, in GOOGLE_CLOUD_PROJECT
    prices: TokenPrices  # of `model`; used only to report what each paper cost
    bigquery_usd_per_tib: float
    papers_table: str  # fully qualified: project.dataset.table


class ExtractionJudgeSettings(AgentSettings):
    """How the judge scores benchmark extraction runs and where runs and scores are kept."""

    prompt_name: str
    adjudication_prompt_name: str
    max_concurrency: int
    call_timeout_s: float
    prices: TokenPrices
    reference_workbook: Path
    benchmark_file: Path
    runs_dataset: str  # in GOOGLE_CLOUD_PROJECT, next to data_extraction.dataset
    report_dir: Path


class BenchmarkSplit(BaseModel):
    """The hand-extracted papers, split into the ones prompts are tuned on and graded on."""

    dev: list[str]
    test: list[str]

    def papers(self, split: Literal["dev", "test"]) -> list[str]:
        return self.dev if split == "dev" else self.test


class SlagCatalogueSettings(BaseModel):
    """Where the cleaned slag catalogue lives and the rules used to build it."""

    dataset: str  # data_extraction.dataset, next to the sheet it is built from
    table: str
    min_coverage_pct: float
    max_range_width: float  # widest range, in wt% points, still read as its midpoint
    heavy_metal_limits: dict[str, float]  # catalogue column -> wt% above which it is flagged


class SimilarSlagSettings(BaseModel):
    """How the similar-slags tool decides which catalogue slags match the user's slag."""

    top_k: int
    max_oxides_out_of_range_cross_type: int
    min_shared_phases_cross_type: int
    min_shared_oxides: int


class QuestionRoutingSettings(BaseModel):
    """How a user's question is read into a form and turned into tool calls and evidence."""

    prompt_name: str
    examples_name: str  # worked question-to-form examples, prompts/<name>.yaml
    examples_k: int = Field(gt=0)  # examples shown with each message, the most similar first
    max_listed_values: int  # text columns with at most this many values list them for the reader
    search_top_k: int  # paper passages handed to the answer model
    evidence_max_chars: int  # longest evidence text handed to the answer model
    # A lookup-only answer backed by fewer papers than this searches the papers too
    min_lookup_papers: int = Field(default=2, ge=0)


class OxideRange(BaseModel):
    """Typical wt% range of one oxide in one slag type, with its typical average if known."""

    min: float
    max: float
    avg_min: float | None = None  # equal to avg_max when a single average is given
    avg_max: float | None = None
    note: str | None = None

    @model_validator(mode="after")
    def _check_bounds(self) -> "OxideRange":
        if self.min > self.max:
            raise ValueError(f"min {self.min} is above max {self.max}")
        if (self.avg_min is None) != (self.avg_max is None):
            raise ValueError("give both avg_min and avg_max, or neither")
        if (
            self.avg_min is not None
            and self.avg_max is not None
            and not self.min <= self.avg_min <= self.avg_max <= self.max
        ):
            raise ValueError(
                f"average {self.avg_min}-{self.avg_max} is outside range {self.min}-{self.max}"
            )
        return self


class SlagTypeReference(BaseModel):
    """What a typical slag of one type looks like: its oxide ranges and major phases."""

    label: str
    process: str
    oxides: dict[str, OxideRange]  # keyed by slag-catalogue column, e.g. cao_pct
    mineral_phases: list[str]  # standard names from SlagReference.phase_names


class SlagReference(BaseModel):
    """Typical slag compositions from CNS, and the names papers use for each mineral phase."""

    slag_types: dict[str, SlagTypeReference]  # keyed by steel_slag_type, e.g. EAF
    phase_names: dict[str, list[str]]  # standard phase name -> every name to match

    @model_validator(mode="after")
    def _check_phases(self) -> "SlagReference":
        for slag_type, reference in self.slag_types.items():
            unknown = set(reference.mineral_phases) - set(self.phase_names)
            if unknown:
                raise ValueError(f"{slag_type}: phases missing from phase_names: {unknown}")
        # One name must point to one phase, or matching notes would be ambiguous
        owners: dict[str, str] = {}
        for phase, names in self.phase_names.items():
            for name in names:
                key = name.casefold()
                if key in owners and owners[key] != phase:
                    raise ValueError(f"'{name}' is listed under {owners[key]} and {phase}")
                owners[key] = phase
        return self


class ModelPrice(BaseModel):
    """Gemini list price in USD per 1 million tokens."""

    input: float
    output: float


class EvaluationSettings(BaseModel):
    """Where the human-labelled papers live, where run reports go, and model prices."""

    labels_table: str  # fully qualified: project.dataset.table
    output_dir: Path
    # Only models with both prices filled in; others get token counts without a cost
    prices: dict[str, ModelPrice] = {}


class GatewayModel(BaseModel):
    """One model the gateway serves: the name the chat shows and the extra request fields."""

    label: str
    request: dict[str, Any] = {}  # e.g. Qwen's chat_template_kwargs; {} for none
    # Sent instead of request when the user turns thinking on; None: thinking can't be switched
    thinking_request: dict[str, Any] | None = None

    @property
    def supports_thinking(self) -> bool:
        return self.thinking_request is not None


class LlmGatewaySettings(BaseModel):
    """The LiteLLM gateway every chat-time model is called through (docs/adr/005)."""

    base_url: str
    api_key: SecretStr
    timeout_s: float
    reader_model: str  # reads a question into a form
    answer_model: str  # writes the answer from the evidence
    models: dict[str, GatewayModel]  # every model the gateway serves, by its LiteLLM name

    @model_validator(mode="after")
    def _jobs_use_listed_models(self) -> "LlmGatewaySettings":
        for job in ("reader_model", "answer_model"):
            if getattr(self, job) not in self.models:
                raise ValueError(f"llm_gateway.{job} must be one of llm_gateway.models")
        return self


class AnswerSettings(BaseModel):
    """How the answer model writes; the model itself is llm_gateway.answer_model."""

    prompt_name: str
    temperature: float
    # None: no cap. Thinking models count their reasoning here too, so a cap can cut the
    # answer short with no error
    max_tokens: int | None = None


class Settings(BaseModel):
    """Everything the paper fetcher needs, from configs/ and the environment."""

    fetch: FetchSettings
    relevance: RelevanceRules
    drive: DriveSettings
    registry: RegistrySettings
    openalex_api_key: SecretStr
    contact_email: str
    drive_folder_id: str
    # Exactly one Google sign-in is used: a service account (CI) or a personal login (local)
    google_service_account_file: Path | None = None
    google_oauth_client_file: Path | None = None
    google_oauth_token_file: Path = DEFAULT_GOOGLE_TOKEN_PATH
    # BigQuery is optional: without a project the fetcher skips the registry
    gcp_project: str | None = None
    # Separate from the Drive sign-in, which may be a personal login without BigQuery access
    gcp_credentials_file: Path | None = None


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Environment variable {name} is not set (see .env.example)")
    return value


def _optional_path_env(name: str) -> Path | None:
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    path = Path(value).expanduser()
    if not path.is_file():
        raise RuntimeError(f"{name} points to {path}, which does not exist (see README)")
    return path


def _read_base_config(config_path: Path) -> dict[str, Any]:
    """Load .env into the environment and return the parsed YAML config."""
    load_dotenv(PROJECT_ROOT / ".env")
    raw_config: dict[str, Any] = yaml.safe_load(config_path.read_text())
    return raw_config


def _agent_section(raw_config: dict[str, Any], name: str) -> dict[str, Any]:
    """Merge the shared `llm:` defaults with one agent's section; the agent's values win."""
    overrides = {key: value for key, value in raw_config[name].items() if value is not None}
    return {**raw_config["llm"], **overrides}


def _papers_table(raw_config: dict[str, Any]) -> str:
    """The fully qualified papers table that the agents read from and write to."""
    registry = RegistrySettings(**raw_config["registry"])
    # The override lets Gemini bill one project while the papers table lives in another
    return os.environ.get("BIGQUERY_PAPERS_TABLE", "").strip() or (
        f"{_require_env('GOOGLE_CLOUD_PROJECT')}.{registry.dataset}.{registry.table}"
    )


def load_papers_table(config_path: Path = BASE_CONFIG_PATH) -> str:
    """The fully qualified papers table (registry), where paper titles, authors and DOIs live."""
    return _papers_table(_read_base_config(config_path))


def load_settings(config_path: Path = BASE_CONFIG_PATH) -> Settings:
    """Build settings from the YAML config plus secrets from the environment or .env."""
    raw_config = _read_base_config(config_path)
    return Settings(
        **raw_config,
        openalex_api_key=SecretStr(_require_env("OPENALEX_API_KEY")),
        contact_email=_require_env("OPENALEX_CONTACT_EMAIL"),
        drive_folder_id=_require_env("DRIVE_FOLDER_ID"),
        google_service_account_file=_optional_path_env("GOOGLE_APPLICATION_CREDENTIALS"),
        google_oauth_client_file=_optional_path_env("GOOGLE_OAUTH_CLIENT_FILE"),
        # Unlike the paths above this may not exist yet: the first sign-in creates it
        google_oauth_token_file=Path(
            os.environ.get("GOOGLE_OAUTH_TOKEN_FILE", "").strip() or DEFAULT_GOOGLE_TOKEN_PATH
        ).expanduser(),
        gcp_project=os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip() or None,
        gcp_credentials_file=_optional_path_env("GCP_CREDENTIALS_FILE"),
    )


def load_gcp_settings() -> GcpSettings:
    """Read the GCP project and region from the environment or .env."""
    load_dotenv(PROJECT_ROOT / ".env")
    # ADK reads this flag itself; this project always calls Gemini through Vertex AI
    os.environ.setdefault("GOOGLE_GENAI_USE_ENTERPRISE", "TRUE")
    return GcpSettings(
        project=_require_env("GOOGLE_CLOUD_PROJECT"),
        location=_require_env("GOOGLE_CLOUD_LOCATION"),
        credentials_file=_optional_path_env("GCP_CREDENTIALS_FILE"),
        data_project=os.environ.get("BIGQUERY_DATA_PROJECT", "").strip() or None,
    )


def load_screening_settings(config_path: Path = BASE_CONFIG_PATH) -> ScreeningSettings:
    """Build the screening agent's settings; needs no OpenAlex or Drive secrets."""
    raw_config = _read_base_config(config_path)
    return ScreeningSettings(
        **_agent_section(raw_config, "screening"), papers_table=_papers_table(raw_config)
    )


def load_abstract_extraction_settings(
    config_path: Path = BASE_CONFIG_PATH,
) -> AbstractExtractionSettings:
    """Build the abstract-extraction agent's settings; needs no OpenAlex secrets."""
    raw_config = _read_base_config(config_path)
    return AbstractExtractionSettings(
        **_agent_section(raw_config, "abstract_extraction"),
        papers_table=_papers_table(raw_config),
    )


def load_data_extraction_settings(
    config_path: Path = BASE_CONFIG_PATH,
) -> DataExtractionSettings:
    """Build the data-extraction agent's settings; needs no OpenAlex secrets."""
    raw_config = _read_base_config(config_path)
    return DataExtractionSettings(
        **_agent_section(raw_config, "data_extraction"),
        papers_table=_papers_table(raw_config),
    )


def load_extraction_judge_settings(
    config_path: Path = BASE_CONFIG_PATH,
) -> ExtractionJudgeSettings:
    """Build the extraction judge's settings, with its file paths made absolute."""
    section = _agent_section(_read_base_config(config_path), "extraction_judge")
    for key in ("reference_workbook", "benchmark_file", "report_dir"):
        section[key] = PROJECT_ROOT / section[key]
    return ExtractionJudgeSettings(**section)


def load_benchmark_split(path: Path) -> BenchmarkSplit:
    """Read the dev and test paper IDs; a paper in both would let a prompt see its grader.

    Raises:
        ValueError: If a paper is listed in both splits.
    """
    split = BenchmarkSplit(**yaml.safe_load(path.read_text()))
    overlap = set(split.dev) & set(split.test)
    if overlap:
        raise ValueError(f"{path.name}: papers in both dev and test: {sorted(overlap)}")
    return split


def load_evaluation_settings(
    papers_table: str, config_path: Path = BASE_CONFIG_PATH
) -> EvaluationSettings:
    """Build evaluation settings; the labels table sits next to the papers table."""
    raw_config = _read_base_config(config_path)
    project_and_dataset = papers_table.rsplit(".", 1)[0]
    prices = {
        model: ModelPrice(**price)
        for model, price in (raw_config.get("pricing") or {}).items()
        if price.get("input") is not None and price.get("output") is not None
    }
    return EvaluationSettings(
        labels_table=f"{project_and_dataset}.{raw_config['evaluation']['table']}",
        output_dir=PROJECT_ROOT / raw_config["evaluation"]["output_dir"],
        prices=prices,
    )


def load_pdf_parsing_settings(
    config_path: Path = BASE_CONFIG_PATH,
) -> PdfParsingSettings:
    """Build PDF-parsing settings from the YAML config."""
    raw_config = _read_base_config(config_path)
    return PdfParsingSettings(**raw_config["pdf_parsing"])


def load_extraction_tables_settings(
    config_path: Path = BASE_CONFIG_PATH,
) -> ExtractionTablesSettings:
    """Build the extraction tables' location from the YAML config."""
    raw_config = _read_base_config(config_path)["data_extraction"]
    return ExtractionTablesSettings(
        dataset=raw_config["dataset"],
        location=raw_config["location"],
        export_dir=PROJECT_ROOT / raw_config["export_dir"],
    )


def load_drive_connection_settings() -> DriveConnectionSettings:
    """Load Drive authentication and source-folder settings from the environment."""
    load_dotenv(PROJECT_ROOT / ".env")
    return DriveConnectionSettings(
        folder_id=_require_env("DRIVE_FOLDER_ID"),
        service_account_file=_optional_path_env("GOOGLE_APPLICATION_CREDENTIALS"),
        oauth_client_file=_optional_path_env("GOOGLE_OAUTH_CLIENT_FILE"),
        oauth_token_file=Path(
            os.environ.get("GOOGLE_OAUTH_TOKEN_FILE", "").strip() or DEFAULT_GOOGLE_TOKEN_PATH
        ).expanduser(),
    )


def load_figure_extraction_settings(
    config_path: Path = BASE_CONFIG_PATH,
) -> FigureExtractionSettings:
    """Build figure-extraction settings; the output folder is resolved from the project root."""
    raw_config = _read_base_config(config_path)["figure_extraction"]
    return FigureExtractionSettings(
        **{**raw_config, "output_dir": PROJECT_ROOT / raw_config["output_dir"]}
    )


def load_figure_reading_settings(
    config_path: Path = BASE_CONFIG_PATH,
) -> FigureReadingSettings:
    """Build the figure-reading agent's settings; needs no OpenAlex, Drive or BigQuery secrets."""
    raw_config = _read_base_config(config_path)
    section = _agent_section(raw_config, "figure_reading")
    return FigureReadingSettings(**section)


def load_paper_qa_settings(
    config_path: Path = BASE_CONFIG_PATH, section_name: str = "paper_qa"
) -> PaperQaSettings:
    """Build the question-writing agent's settings; the output folder is under the project.

    section_name "knowledge_qa" gives the settings for the key-fact questions.
    """
    section = _agent_section(_read_base_config(config_path), section_name)
    return PaperQaSettings(**{**section, "output_dir": PROJECT_ROOT / section["output_dir"]})


def load_sft_evidence_settings(config_path: Path = BASE_CONFIG_PATH) -> SftEvidenceSettings:
    """Build step B's settings; both folders are under the project."""
    section = _read_base_config(config_path)["sft_evidence"]
    keys = ("questions_dir", "table_questions_dir", "output_dir")
    folders = {key: PROJECT_ROOT / section[key] for key in keys}
    return SftEvidenceSettings(**{**section, **folders})


def load_small_talk_settings(config_path: Path = BASE_CONFIG_PATH) -> SmallTalkSettings:
    """Build the small-talk examples' settings; the folder is under the project."""
    section = _read_base_config(config_path)["sft_small_talk"]
    return SmallTalkSettings(**{**section, "output_dir": PROJECT_ROOT / section["output_dir"]})


def load_table_qa_settings(config_path: Path = BASE_CONFIG_PATH) -> TableQaSettings:
    """Build the table questions' settings; the folder is under the project."""
    section = _read_base_config(config_path)["table_qa"]
    return TableQaSettings(**{**section, "output_dir": PROJECT_ROOT / section["output_dir"]})


def load_sft_answer_settings(config_path: Path = BASE_CONFIG_PATH) -> SftAnswerSettings:
    """Build step C's settings; both folders are under the project."""
    section = _read_base_config(config_path)["sft_answers"]
    folders = {key: PROJECT_ROOT / section[key] for key in ("evidence_dir", "output_dir")}
    return SftAnswerSettings(**{**section, **folders})


def load_sft_dataset_settings(config_path: Path = BASE_CONFIG_PATH) -> SftDatasetSettings:
    """Build the fine-tuning dataset settings; both folders are under the project."""
    section = _read_base_config(config_path)["sft_dataset"]
    folders = {key: PROJECT_ROOT / section[key] for key in ("qa_dir", "general_dir", "output_dir")}
    return SftDatasetSettings(**{**section, **folders})


def load_sft_v2_dataset_settings(config_path: Path = BASE_CONFIG_PATH) -> SftV2DatasetSettings:
    """Build step E's settings; the folders are under the project."""
    section = _read_base_config(config_path)["sft_dataset_v2"]
    keys = ("evidence_dir", "answers_dir", "small_talk_dir", "output_dir")
    return SftV2DatasetSettings(**{**section, **{k: PROJECT_ROOT / section[k] for k in keys}})


def load_sft_training_settings(
    config_path: Path = BASE_CONFIG_PATH, section_name: str = "sft_training"
) -> SftTrainingSettings:
    """Build the fine-tuning settings from a section (sft_training: v1, sft_training_v2);
    the folders are under the project."""
    section = _read_base_config(config_path)[section_name]
    folders = {
        key: PROJECT_ROOT / section[key] for key in ("data_dir", "output_dir", "figure_path")
    }
    return SftTrainingSettings(**{**section, **folders})


def load_sft_comparison_settings(config_path: Path = BASE_CONFIG_PATH) -> SftComparisonSettings:
    """Build the base vs fine-tuned comparison settings; paths are under the project."""
    section = _read_base_config(config_path)["sft_comparison"]
    paths = {key: PROJECT_ROOT / section[key] for key in ("adapter_dir", "test_path", "output_dir")}
    return SftComparisonSettings(**{**section, **paths})


def load_paper_qa_general_settings(
    config_path: Path = BASE_CONFIG_PATH,
) -> PaperQaGeneralSettings:
    """Build the pair-rewriting agent's settings; both folders are under the project."""
    section = _agent_section(_read_base_config(config_path), "paper_qa_general")
    folders = {key: PROJECT_ROOT / section[key] for key in ("qa_dir", "output_dir")}
    return PaperQaGeneralSettings(**{**section, **folders})


def load_table_description_settings(
    config_path: Path = BASE_CONFIG_PATH,
) -> TableDescriptionSettings:
    """Build the table-describing agent's settings; needs no OpenAlex, Drive or BigQuery secrets."""
    raw_config = _read_base_config(config_path)
    return TableDescriptionSettings(**_agent_section(raw_config, "table_description"))


def load_embedding_settings(config_path: Path = BASE_CONFIG_PATH) -> EmbeddingSettings:
    """Build chunking and embedding settings from the YAML config."""
    raw_config = _read_base_config(config_path)
    return EmbeddingSettings(**raw_config["embedding"])


def load_retrieval_eval_set(path: Path = RETRIEVAL_EVAL_PATH) -> RetrievalEvalSet:
    """Read the fixed retrieval test set from configs/retrieval_eval.yaml."""
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return RetrievalEvalSet(**raw)


def load_slag_catalogue_settings(config_path: Path = BASE_CONFIG_PATH) -> SlagCatalogueSettings:
    """Build the slag catalogue's settings; its dataset is the extraction tables' dataset."""
    raw_config = _read_base_config(config_path)
    return SlagCatalogueSettings(
        dataset=raw_config["data_extraction"]["dataset"], **raw_config["slag_catalogue"]
    )


def load_similar_slag_settings(config_path: Path = BASE_CONFIG_PATH) -> SimilarSlagSettings:
    """Build the similar-slags tool's matching rules from the YAML config."""
    return SimilarSlagSettings(**_read_base_config(config_path)["similar_slags"])


def load_question_routing_settings(
    config_path: Path = BASE_CONFIG_PATH,
) -> QuestionRoutingSettings:
    """Build the question reader's and router's settings from the YAML config."""
    return QuestionRoutingSettings(**_read_base_config(config_path)["question_routing"])


def load_slag_reference(path: Path = SLAG_REFERENCE_PATH) -> SlagReference:
    """Read the typical slag ranges and phase names from configs/slag_reference.yaml."""
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return SlagReference(**raw)


def load_llm_gateway_settings(config_path: Path = BASE_CONFIG_PATH) -> LlmGatewaySettings:
    """Build the gateway's settings: models from the YAML config, URL and key from .env."""
    raw_config = _read_base_config(config_path)
    return LlmGatewaySettings(
        **raw_config["llm_gateway"],
        base_url=_require_env("LLM_GATEWAY_URL"),
        api_key=SecretStr(_require_env("LLM_GATEWAY_KEY")),
    )


def load_answer_settings(config_path: Path = BASE_CONFIG_PATH) -> AnswerSettings:
    """Build the answer model's prompt and sampling settings from the YAML config."""
    return AnswerSettings(**_read_base_config(config_path)["answer"])
