"""Record types shared across modules."""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

# Bands from prompts/screen_relevance.yaml (v2): the score is P(relevant), so a score near
# either end is a confident decision and the middle is not
HIGH_CONFIDENCE_MIN_SCORE = 0.85
HIGH_CONFIDENCE_MAX_SCORE = 0.15
MEDIUM_CONFIDENCE_MIN_SCORE = 0.70
MEDIUM_CONFIDENCE_MAX_SCORE = 0.30  # exclusive


@dataclass(frozen=True, slots=True)
class Paper:
    """One OpenAlex work, reduced to the fields the pipeline uses."""

    openalex_id: str  # short form, e.g. "W2068066265"
    title: str
    abstract: str
    doi: str | None
    year: int | None
    free_pdf_url: str | None  # publisher or repository copy, costs nothing
    paid_pdf_url: str | None  # OpenAlex cached copy, billed per download
    authors: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    language: str | None = None  # ISO 639-1 code from OpenAlex, e.g. "en"


@dataclass(frozen=True, slots=True)
class ImagePlacement:
    """Locate an image resource on a source PDF page."""

    page_number: int
    bbox: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class ParsedImage:
    """Describe one extracted image resource and its source-page placements."""

    xref: int
    file_name: str
    width: int
    height: int
    placements: tuple[ImagePlacement, ...]
    image_bytes: bytes


@dataclass(frozen=True, slots=True)
class ContentPlacement:
    """Locate a parsed text or table block on a source PDF page."""

    page_number: int
    bbox: tuple[float, float, float, float]
    coordinate_origin: str


@dataclass(frozen=True, slots=True)
class ParsedContentBlock:
    """Store one parsed text or table item with its source-page placements."""

    kind: Literal["text", "table"]
    label: str
    text: str
    placements: tuple[ContentPlacement, ...]


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """Store parsed text, tables, legacy image resources and optional figure crops."""

    text_parser: str
    image_parser: str
    page_count: int
    markdown: str
    tables: tuple[str, ...]
    images: tuple[ParsedImage, ...]
    content_blocks: tuple[ParsedContentBlock, ...] = ()
    figures: tuple["RenderedFigure", ...] = ()


@dataclass(frozen=True, slots=True)
class ParsedPaper:
    """The text, tables and figures of one paper, read back from its parsed.json in Drive."""

    openalex_id: str
    markdown: str
    tables: tuple[str, ...]
    # Empty for papers parsed before content blocks existed; the Markdown is used then
    content_blocks: tuple[ParsedContentBlock, ...] = ()
    figures: tuple["PaperFigure", ...] = ()  # in the order parsed.json lists them
    # Gemini's description of each described table, keyed by its position in content_blocks
    table_descriptions: dict[int, "TableDescription"] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Tokens one or more model calls used, as reported by the provider."""

    input_tokens: int = 0  # prompt text plus attachments such as images
    cached_tokens: int = 0  # part of input_tokens billed at the cached rate
    output_tokens: int = 0  # includes thinking for calls made through the shared runner
    thinking_tokens: int = 0  # separately reported reasoning for legacy callers only

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            thinking_tokens=self.thinking_tokens + other.thinking_tokens,
        )


# x0, y0, x1, y1 in PDF points, measured from the page's top-left corner
PageBox = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class CaptionBlock:
    """A "Fig. N ..." text block on a page, used to name the figure above or below it."""

    page_number: int
    bbox: PageBox
    text: str
    figure_number: str  # as printed after "Fig."/"Figure", e.g. "3" or "3a"


@dataclass(frozen=True, slots=True)
class Figure:
    """Store a figure region and its matched caption metadata.
    caption_block is None when no exact caption block is available, including captions
    recovered from the figure region's text layer.
    """

    page_number: int
    bbox: PageBox
    figure_type: str
    type_confidence: float
    caption: str = ""
    figure_number: str | None = None
    caption_block: CaptionBlock | None = None


@dataclass(frozen=True, slots=True)
class RenderedFigure:
    """Store a figure crop and its source metadata before artifact publication.
    Width and height are PNG pixels; the figure's boxes are top-left PDF points.
    pdf_text is the source PDF text layer inside the crop, not OCR or model output.
    """

    figure: Figure
    file_name: str
    width: int
    height: int
    render_dpi: int
    pdf_text: str
    image_bytes: bytes


ChunkKind = Literal["text", "table", "figure"]


@dataclass(frozen=True, slots=True)
class Chunk:
    """One retrievable piece of a paper, with the section and pages it came from."""

    paper_id: str
    kind: ChunkKind
    section: str  # heading the text sits under; "" before the first heading
    text: str
    position: int  # order within the paper, so neighbours can be found
    pages: tuple[int, ...] = ()  # PDF pages the text sits on; () when unknown
    figure_captions: tuple[str, ...] = ()  # captions of the figures this text mentions
    parse_generation: str = ""  # the parse this chunk came from; "" when it was not recorded
    paper_title: str = ""  # the paper's title from the registry; "" when it was not looked up
    # Lines of a table chunk taken from its description; paper selection skips them
    description_lines: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PaperForScreening:
    """One row of the BigQuery papers table, reduced to what the screening agent reads."""

    openalex_id: str
    title: str
    abstract: str
    year: int | None
    keywords: tuple[str, ...]


def confidence_for_score(score: float) -> Literal["High", "Medium", "Low"]:
    """Map a 0-1 relevance probability to the confidence band the screening prompt defines."""
    if score >= HIGH_CONFIDENCE_MIN_SCORE or score <= HIGH_CONFIDENCE_MAX_SCORE:
        return "High"
    if score >= MEDIUM_CONFIDENCE_MIN_SCORE or score < MEDIUM_CONFIDENCE_MAX_SCORE:
        return "Medium"
    return "Low"


class RelevanceDecision(BaseModel):
    """The screening agent's verdict on one paper; also the agent's output schema."""

    openalex_id: str = ""
    relevant: Literal["Yes", "No", "Unclear"]
    relevance_score: float = Field(ge=0.0, le=1.0)
    relevance_confidence: Literal["High", "Medium", "Low"]
    relevance_reason: str
    supporting_excerpt: str | None = None

    @model_validator(mode="after")
    def _confidence_follows_score(self) -> "RelevanceDecision":
        # The model sometimes picks a band that contradicts its own score; the score wins
        self.relevance_confidence = confidence_for_score(self.relevance_score)
        return self


@dataclass(frozen=True, slots=True)
class PaperForAbstract:
    """A paper whose abstract is missing, and the Drive file holding its PDF."""

    openalex_id: str
    title: str
    drive_file_id: str


class ExtractedAbstract(BaseModel):
    """Gemini's answer when asked for the abstract printed on a paper's first pages."""

    found: bool
    abstract: str | None = None
    heading: str | None = None  # e.g. "Abstract" or "Summary", as printed
    language: str | None = None  # ISO 639-1 code of the abstract text


@dataclass(frozen=True, slots=True)
class FigureToRead:
    """Store one local figure and optional immutable-source identity for model reading."""

    paper_id: str
    image_path: Path
    figure_number: str | None
    caption: str
    pdf_text: str  # words the PDF stores inside the figure; "" for pasted-in pictures
    detected_type: str  # Docling's label, e.g. "line_chart"
    figure_id: str | None = None
    image_sha256: str | None = None


FigureKind = Literal["data_plot", "xrd_pattern", "process_diagram", "micrograph_or_photo", "other"]


# Where in the figure a table column's name was printed
ColumnSource = Literal["x_axis", "y_axis", "legend", "label", "other"]


class TableColumn(BaseModel):
    """One column of the values read off a figure, named exactly as printed."""

    label: str
    unit: str | None = None
    source: ColumnSource
    # First and last tick values when the column is a numeric axis; None otherwise
    axis_min: float | None = None
    axis_max: float | None = None


class ProcessStep(BaseModel):
    """One box or stage of a process diagram, with any conditions printed in it."""

    id: str
    label: str
    conditions: list[str] = Field(default_factory=list)


class ProcessFlow(BaseModel):
    """An arrow between two steps of a process diagram."""

    source: str
    target: str
    label: str | None = None


class FigureReading(BaseModel):
    """Gemini's reading of one figure as printed; values read off plots are approximate.

    Plots are read as a table: columns named as on the axes and legend, one row per value.
    """

    figure_type: FigureKind
    summary: str
    columns: list[TableColumn] = Field(default_factory=list)
    # One list per row, a cell per column, copied as printed (e.g. "12-Hour", "10.3")
    rows: list[list[str]] = Field(default_factory=list)
    phases: list[str] = Field(default_factory=list)  # phases labelled on an XRD pattern
    steps: list[ProcessStep] = Field(default_factory=list)
    flows: list[ProcessFlow] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class TableToDescribe:
    """One table block of a parsed paper, with the paper's text that explains it."""

    paper_id: str
    block_index: int  # position in the manifest's content_blocks
    label: str | None  # "Table 3" from its caption; None when the table has no caption
    table: str  # compact Markdown, caption included
    context: str  # the paper's paragraphs that cite, introduce or define the table; "" if none
    table_sha256: str  # of the block's original text, stored with the description
    paper_title: str = ""  # "" when the registry has no title for the paper
    section: str = ""  # heading of the section the table sits in; "" before the first one
    # Caption and header of the table this uncaptioned one continues onto a new page; "" if none
    previous_table: str = ""


class DescribedColumn(BaseModel):
    """One column header of a table, copied as printed, with what it measures."""

    label: str  # e.g. "ψ" or "UCS (MPa) - 28 d"
    meaning: str | None = None  # in plain words; None when the paper does not say
    unit: str | None = None


class TableTerm(BaseModel):
    """A symbol, abbreviation or sample code of a table, defined as the paper defines it."""

    term: str
    meaning: str


class TableDescription(BaseModel):
    """Gemini's description of one table, in the words a question about it would use.

    Only the paper's own wording is kept; the table's values stay in the table itself.
    """

    summary: str
    columns: list[DescribedColumn] = Field(default_factory=list)
    samples: list[str] = Field(default_factory=list)  # materials or mixes the rows cover
    conditions: list[str] = Field(default_factory=list)  # ages, curing, test methods
    terms: list[TableTerm] = Field(default_factory=list)
    # Other common names of the measured properties, e.g. "compressive strength" for UCS
    synonyms: list[str] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class PaperFigure:
    """One figure of a parsed paper, as the search index reads it from parsed.json."""

    figure_number: str | None  # as printed, e.g. "3" or "3a"; None when no caption matched
    caption: str
    pages: tuple[int, ...]
    reading: FigureReading | None  # None until Gemini has read the figure


# Controlled vocabulary of the CNS input workbook ("10 Controlled Vocab" sheet)
SteelSlagType = Literal[
    "EAF", "BOF", "Ladle", "Stainless Steel", "Electric Arc Furnace Dust-derived",
    "Other Steel Slag",
]  # fmt: skip
PublicationType = Literal[
    "Journal Article", "Conference Paper", "Thesis/Dissertation", "Patent", "Government Report",
    "Technical Report", "Dataset", "Standard", "Other",
]  # fmt: skip
ExtractionConfidence = Literal["High", "Medium", "Low"]
# The workbook sheets that hold experimental data (sheet 1 is per paper, sheet 9 is provenance)
DataSheet = Literal[
    "sheet_02_feedstock_chemistry", "sheet_03_processing", "sheet_04_particle_size",
    "sheet_05_activation", "sheet_06_concrete_performance", "sheet_07_durability",
    "sheet_08_carbon_uptake",
]  # fmt: skip


@dataclass(frozen=True, slots=True)
class PaperCitation:
    """Bibliographic fields of a paper, taken from the registry rather than the model."""

    title: str | None
    authors: tuple[str, ...]
    year: int | None
    doi: str | None


class ExtractedLiterature(BaseModel):
    """Paper-level fields of the Scientific Literature sheet that come from the paper's text."""

    publication_type: PublicationType | None
    journal_or_source: str | None
    country_or_region: str | None
    study_objective: str | None
    abstract_or_key_finding: str | None
    full_text_access: Literal["Open", "Abstract Only", "Restricted", "Unknown"] | None
    relevant_to_scm: Literal["Yes", "No", "Unclear"]
    notes: str | None


class ExtractedMaterial(BaseModel):
    """One distinct steel slag in the paper; every fact about it carries its material_id."""

    material_id: str  # MAT-0001, MAT-0002, ... within this paper
    steel_slag_type: SteelSlagType
    description: str


class ExtractedFact(BaseModel):
    """One value the paper reports, destined for one column of one data sheet."""

    sheet: DataSheet
    field: str  # workbook column header, e.g. "CaO_pct"
    value: str  # in the column's unit, e.g. "20" for a reported 0.20 mass fraction
    reported_value: str  # exactly as printed, with its unit
    material_id: str
    experiment_id: str | None
    mix_id: str | None
    location: str  # page, table or figure
    excerpt: str
    confidence: ExtractionConfidence


class PaperExtraction(BaseModel):
    """Gemini's answer when asked for every workbook value one paper reports."""

    literature: ExtractedLiterature
    materials: list[ExtractedMaterial]
    facts: list[ExtractedFact]


class ExtractedValue(BaseModel):
    """One value of a row: the workbook column it goes in, in that column's unit."""

    field: str  # workbook column header, e.g. "CaO_pct"
    value: str


class ExtractedRow(BaseModel):
    """One row of a data sheet: what it describes and where it is from, stated once."""

    sheet: DataSheet
    material_id: str
    experiment_id: str | None
    mix_id: str | None
    location: str  # table, figure or section
    excerpt: str  # verbatim quote; places the row's values on a page
    confidence: ExtractionConfidence  # the lowest of its values'
    values: list[ExtractedValue]


class RowExtraction(BaseModel):
    """Gemini's answer in rows (prompts with output_format: rows): about a quarter the length
    of PaperExtraction, which repeats a row's IDs and quote for every value."""

    literature: ExtractedLiterature
    materials: list[ExtractedMaterial]
    rows: list[ExtractedRow]

    def to_extraction(self) -> PaperExtraction:
        """The same values as one fact each, sharing their row's IDs, quote and confidence."""
        facts = [
            ExtractedFact(
                sheet=row.sheet,
                field=value.field,
                value=value.value,
                reported_value=value.value,  # rows don't repeat the printed form
                material_id=row.material_id,
                experiment_id=row.experiment_id,
                mix_id=row.mix_id,
                location=row.location,
                excerpt=row.excerpt,
                confidence=row.confidence,
            )
            for row in self.rows
            for value in row.values
        ]
        return PaperExtraction(literature=self.literature, materials=self.materials, facts=facts)


# How a judged cell's extracted value compares with the hand-extracted reference value
CellOutcome = Literal["match", "partial", "mismatch", "missed", "extra"]
CellVerdictLabel = Literal["match", "partial", "mismatch"]
# Whether the paper's text backs the extracted value (judge-extraction --adjudicate)
AdjudicationLabel = Literal["supported", "unsupported", "unclear"]


class CellVerdict(BaseModel):
    """The judge's call on one column where both rows of a pair hold a value."""

    column: str  # workbook header
    verdict: CellVerdictLabel
    reason: str


class RowPair(BaseModel):
    """A reference row and the extracted row that records the same material and experiment."""

    reference_row: int  # R number shown to the judge
    extracted_row: int  # E number shown to the judge
    cells: list[CellVerdict]


class TableJudgement(BaseModel):
    """The judge's answer for one paper and one sheet: which rows pair up, and their cells."""

    pairs: list[RowPair]


class ClaimVerdict(BaseModel):
    """Whether the paper's text supports one extracted value the reference disputes."""

    claim_id: int
    verdict: AdjudicationLabel
    reason: str


class Adjudication(BaseModel):
    """The adjudicator's answer for one paper's disputed values."""

    verdicts: list[ClaimVerdict]


@dataclass(slots=True)
class JudgedCell:
    """One data cell of one paper and sheet, compared between reference and extraction.

    Cells empty on both sides are not kept: they are neither right nor wrong.
    """

    source_id: str
    table: str
    column: str  # workbook header
    reference_row: int | None  # None when the extracted row has no reference partner
    extracted_row: int | None  # None when the reference row was not extracted
    reference_value: str | None
    extracted_value: str | None
    outcome: CellOutcome
    reason: str = ""
    adjudication: AdjudicationLabel | None = None
    adjudication_reason: str = ""


@dataclass(frozen=True, slots=True)
class JudgedTable:
    """Row and filled-cell counts of one paper's sheet on each side, for fill rates."""

    source_id: str
    table: str
    reference_rows: int
    extracted_rows: int
    reference_filled: int  # data cells holding a value
    extracted_filled: int
    matched_rows: int | None  # None for sheets the judge doesn't compare (provenance)


@dataclass(frozen=True, slots=True)
class ExtractionRun:
    """One extract-data run over a benchmark split, kept so prompt versions can be compared."""

    run_id: str
    prompt_name: str
    prompt_version: int
    model: str
    split: str
    paper_ids: tuple[str, ...]


ChatEventType = Literal["status", "process", "thinking", "token", "citations", "done", "error"]


class Citation(BaseModel):
    """One source an answer cites, as the chat shows it on hover."""

    label: str  # as written in the answer, without brackets, e.g. "P3" or "S1"
    paper_id: str
    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    doi: str | None = None
    pages: list[int] = Field(default_factory=list)


class ReadTrace(BaseModel):
    """How the reader read the message into a form."""

    seconds: float
    is_read: bool  # False: no valid form came back, so the message was searched as typed
    message_type: str
    values_only: bool
    properties: list[str]  # columns asked for, as "<sheet>.<column>"
    filters: list[str]  # e.g. "concrete_performance.scm_replacement_pct = 20"
    chemistry: dict[str, float]  # oxide wt% typed in the message
    about_my_slag: bool
    missing_fields: list[str]
    search_query: str


class ToolStep(BaseModel):
    """One tool the router ran, in order."""

    tool: str  # "similar_slags", "lookup" or "paper_search"
    seconds: float


class SimilarMatchTrace(BaseModel):
    """One catalogue slag matched to the user's slag."""

    label: str  # S1, S2, ... as the evidence names it
    paper_id: str
    material_id: str
    steel_slag_type: str | None
    distance: float | None  # scaled oxide distance; smaller is closer
    shared_phases: list[str]
    match: str  # e.g. "same type, oxides within typical ranges"


class SimilarTrace(BaseModel):
    """The similar-slag search: the slag it matched and what it found."""

    steel_slag_type: str
    oxide_coverage_pct: float
    flags: list[str]
    matches: list[SimilarMatchTrace]


# "asked": the question asks for the column; "filter": a filter is on it; "other": context only
ColumnRole = Literal["asked", "filter", "other"]


class ColumnTrace(BaseModel):
    """One numeric column the lookup returned, summarised across its slags."""

    sheet: str
    column: str
    unit: str
    low: float
    high: float
    values: int
    studies: int
    role: ColumnRole = "other"


class LookupTrace(BaseModel):
    """The table lookup: the queries run, then how the question's filters narrowed the rows."""

    queries: list[str]
    is_cached: bool  # True: the rows came from the tables read once at startup
    paper_count: int | None  # papers the rows were limited to; None: every paper
    rows_read: int
    slags_considered: int
    rows_considered: int
    slags_kept: int
    rows_kept: int
    papers_kept: int
    columns: list[ColumnTrace]
    sheets_without_data: list[str]


class PassageTrace(BaseModel):
    """One paper passage the search returned."""

    label: str  # P1, P2, ... as the evidence names it
    paper_id: str
    title: str
    section: str
    kind: str  # text, table or figure
    pages: list[int]
    score: float  # the reranker's score; higher is closer
    preview: str  # the passage's opening words
    is_in_evidence: bool  # False: cut to keep the evidence within its length limit


class SearchTrace(BaseModel):
    """The paper search: the query it ran and the passages it returned."""

    query: str
    passages: list[PassageTrace]


class ProcessTrace(BaseModel):
    """What happened between the message and the answer, for the chat's Process tab."""

    read: ReadTrace
    planned: list[str]  # the tools the router chose, in order; a fallback search adds one
    tools: list[ToolStep]  # the tools finished so far, in the order they ran
    running: str | None = None  # the tool running now; None once the evidence is ready
    is_done: bool = True  # False while tools are still running
    notes: list[str]  # what the answer model was told to keep in mind, e.g. a fallback search
    similar: SimilarTrace | None = None
    lookup: LookupTrace | None = None
    search: SearchTrace | None = None
    evidence_chars: int  # length of the evidence text the answer model read
    # The question's form (a QuestionForm, kept as JSON: schemas can't import it). The browser
    # sends it back with the next message, so a follow-up still builds on it after a restart
    form: dict[str, Any] | None = None


class KnowledgeStats(BaseModel):
    """What the assistant searches, for the count the chat shows in its header."""

    papers: int  # papers in the search index
    passages: int  # chunks in the search index: text, tables and figures
    tables: int  # extraction tables the lookup reads


# One cell of a table preview: BigQuery's numbers stay numbers, everything else becomes text
PreviewCell = str | int | float | bool | None


class SourceColumn(BaseModel):
    """One column of a table the assistant reads."""

    name: str
    type: str  # BigQuery type, e.g. STRING
    description: str | None


class SourceTable(BaseModel):
    """One extraction table the assistant reads, for the sources page."""

    name: str  # the table's name in its dataset, e.g. sheet_02_feedstock_chemistry
    table_id: str  # project.dataset.table
    sheet: str  # workbook tab the table stores, e.g. "6 Concrete Performance"
    description: str | None
    row_count: int
    modified: datetime | None
    columns: list[SourceColumn]


class SourceRowPage(BaseModel):
    """One page of a table's rows, each in the order of the table's columns."""

    rows: list[list[PreviewCell]]
    total: int  # rows in the table
    offset: int  # position of the page's first row


class SourcePaper(BaseModel):
    """One paper in the search index, with its registry details, for the sources page."""

    paper_id: str  # OpenAlex id
    title: str | None  # None when the paper has no registry row
    authors: list[str]
    keywords: list[str]
    year: int | None
    doi: str | None
    abstract: str | None
    drive_link: str | None
    added_at: datetime | None
    passages: int  # chunks of this paper in the search index


class SourcePaperPage(BaseModel):
    """One page of the indexed papers that match a search."""

    papers: list[SourcePaper]
    total: int  # papers matching the search, across every page
    offset: int  # position of the page's first paper among them


class ChatEvent(BaseModel):
    """One event the chat streams while an answer is written (order: docs/adr/005)."""

    type: ChatEventType
    # The status step, the next piece of reasoning or of the answer, or the error message
    text: str = ""
    citations: list[Citation] = Field(default_factory=list)  # only on a "citations" event
    process: ProcessTrace | None = None  # only on a "process" event


class AnswerRecord(BaseModel):
    """One setup's answer to one answer test question, with what it was built from."""

    question_id: str
    setup: str
    model: str
    rag: bool
    answer: str = ""
    evidence: str = ""  # what the answer model read; empty without RAG
    tools: list[str] = Field(default_factory=list)  # the tools the router ran, in order
    citations: list[Citation] = Field(default_factory=list)
    seconds: float = 0.0
    error: str | None = None  # set when answering failed; a rerun tries the question again


FactVerdict = Literal["correct", "partly", "not_needed", "missing", "wrong"]


class FactJudgement(BaseModel):
    """The judge's verdict on one key fact of an answer test question."""

    fact_number: int  # 1-based, in the order the key facts were given
    verdict: FactVerdict
    note: str = ""  # what the answer said instead, when not correct


class AnswerJudgement(BaseModel):
    """The judge's grading of one answer (the judge's JSON output)."""

    facts: list[FactJudgement]
    wrong_claims: list[str]  # statements that contradict the key facts, sources or evidence
    unsupported_claims: list[str]  # specific claims backed by neither sources nor evidence
    refused: bool  # the answer says it can't answer or the information isn't available
    verdict: Literal["correct", "partial", "incorrect"]
    reason: str  # one sentence


class JudgedAnswer(BaseModel):
    """One judged answer, saved with the judge model and what judging it cost."""

    question_id: str
    setup: str
    judge_model: str
    judgement: AnswerJudgement | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = 0.0
    error: str | None = None  # set when judging failed; a rerun tries the answer again
