# Steel-Slag-SLM

## Install

```bash
uv sync
cp .env.example .env   # then fill in your own values
uv run pytest
```

## Repository layout

| Folder | Holds |
|---|---|
| `src/steel_slag_slm/` | The Python package: `data/`, `llm/`, `rag/`, `agents/`, `evaluation/`, `pipelines/` and the CLI |
| `configs/` | Settings (`base.yaml`): model names, paths, parameters |
| `prompts/` | One prompt template per file |
| `tests/` | `unit/` mirrors the package; `integration/` calls real services |
| `docs/` | Setup guides, experiments, and decision records in `docs/adr/` |
| `scripts/` | Small developer utilities |
| `notebooks/`, `reports/` | Exploration and weekly report assets |
| `backend/` | Chat API (FastAPI): routes, sessions and streaming only; added with the chat app |
| `frontend/` | Chat UI (React + Vite + TypeScript, its own `package.json`); added with the chat app |

The chat logic itself lives in `src/steel_slag_slm/pipelines/answer_message.py`, so the CLI,
tests and API share it. See [ADR 005](docs/adr/005-chat-interface.md) for the stack and the
streamed event contract.

## Chat models (LiteLLM)

Every chat-time model (Gemini and Qwen) is called through the team's LiteLLM gateway, with
`GatewayClient` in `src/steel_slag_slm/llm/gateway.py`.

```bash
# in .env: LLM_GATEWAY_URL and LLM_GATEWAY_KEY (see .env.example)
uv run pytest -m integration tests/integration/test_llm_gateway_live.py  # every model, live
```

- Models and which job uses which: the `llm_gateway:` section of `configs/base.yaml`. A model
  the gateway adds is one more line under `models:`, with any extra request fields it needs.
- Qwen3 is served by vLLM with `chat_template_kwargs: {enable_thinking: false}`, so it answers
  without a `<think>` block.

The answer model writes the chat answer from the evidence text that question routing prepares
(prompt: `prompts/answer_question.yaml`, settings: `answer:` in `configs/base.yaml`). To compare
models on the same evidence, save it to a file and run:

```bash
uv run answer "What strength does 20% BOF slag concrete reach?" --evidence evidence.txt --model qwen3-8b
uv run pytest -m integration tests/integration/test_answer_writer_live.py  # every model, live
```

It streams the answer, then lists any `[S#]`/`[P#]` label it cites that the evidence lacks.

## Chat API

`backend/app.py` serves the chat over HTTP (endpoints and event contract:
[ADR 005](docs/adr/005-chat-interface.md)). Each message is read, routed to the tools,
answered from the evidence and streamed with its citations. Startup takes about a minute (it
loads the search index and models); it needs the LiteLLM gateway, BigQuery and Drive, like
`ask`.

```bash
uv run uvicorn backend.app:app --reload --port 8765
curl -N -X POST localhost:8765/chat -H 'content-type: application/json' \
  -d '{"session_id": "'"$(uuidgen)"'", "message": "What is steel slag used for?"}'
```

## Chat UI

`frontend/` is the chat in the browser (React + Vite + TypeScript). It needs Node 20 or newer,
and the chat API above running on port 8765; the Vite server forwards API calls to it.

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173
npm test           # unit tests (Vitest)
npm run lint       # oxlint; `npm run build` also type-checks
```

"Add your slag" saves the user's slag profile (type, oxides, phases) in the browser and sends it to
every new chat. Each `[S#]`/`[P#]` label in an answer shows its paper, authors, year, DOI and
pages on hover; a label the evidence lacks is struck through.

## Paper fetcher

A background job (GitHub Actions, every night) that searches [OpenAlex](https://openalex.org)
for open-access steel slag papers, keeps the relevant ones, skips anything already in the
shared Google Drive folder, and uploads the new PDFs there. It runs once per member's OpenAlex
key until each key's daily budget is used up, with no manual steps.

**Setup, launch, daily workflow and troubleshooting:
[docs/paper_fetcher_setup.md](docs/paper_fetcher_setup.md).**

- Search queries and relevance rules: `configs/base.yaml`
- Code: `src/steel_slag_slm/data/` (OpenAlex, Drive, relevance) and
  `src/steel_slag_slm/pipelines/fetch_papers.py`
- Schedule: `.github/workflows/fetch_papers.yml`

## Relevance screening

An ADK agent running Gemini on Vertex AI reads papers in the BigQuery `papers` table that have
no decision yet (`relevant IS NULL`). It judges each one from its title, abstract and keywords
using [prompts/screen_relevance.yaml](prompts/screen_relevance.yaml), then fills in `relevant`,
`relevance_score`, `relevance_confidence`, `relevance_reason` and `supporting_excerpt`.

```bash
gcloud auth application-default login         # once; uses your own Google account
# in .env: GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION, BIGQUERY_PAPERS_TABLE (see .env.example)
uv run screen-papers --max-papers 5 --dry-run  # log decisions, write nothing
uv run screen-papers                           # screen everything still unscreened
uv run pytest -m integration                   # 3 obvious cases against real Gemini
```

- Model, batch size and concurrency: the `llm:` and `screening:` sections of `configs/base.yaml`
- A paper whose screening fails stays unscreened and is retried on the next run.
- `supporting_excerpt` is kept only if it really appears in the abstract (or the title).
- Code: `src/steel_slag_slm/agents/` (shared ADK helpers plus the screener),
  `data/bigquery_store.py` and `pipelines/screen_papers.py`. A new agent adds a prompt, an
  output schema, a small agent module and a pipeline, and reuses the rest.

## Missing abstracts

Some papers have no abstract on OpenAlex. `fill-abstracts` downloads each one's PDF from Drive,
sends its first 3 pages to Gemini with
[prompts/extract_abstract.yaml](prompts/extract_abstract.yaml), and writes the abstract back to
the `papers` table. It runs nightly after the fetch, and can be run by hand:

```bash
uv run fill-abstracts --max-papers 5 --dry-run  # log the abstracts, write nothing
uv run fill-abstracts                           # every paper still missing an abstract
```

`abstract_source` records where each abstract came from:

| Value | Meaning |
|---|---|
| `openalex` | From OpenAlex |
| `pdf` | From the PDF, and found in the pages' text (margin line numbers ignored) |
| `pdf_unverified` | From the PDF, but the pages are scanned or their text is garbled, so it couldn't be checked |
| `pdf_mismatch` | Gemini's text wasn't on the pages; nothing stored |
| `not_found` | No abstract in the first pages (e.g. retraction notes, editorials) |

A paper whose PDF can't be read, or whose Gemini call fails or takes over 2 minutes, stays empty
and is retried on the next run. Settings: the `abstract_extraction:` section of
`configs/base.yaml`.

<!-- moved: PDF parsing -> docs/pdf_parsing.md -->
<!-- moved: Data extraction -> docs/data_extraction.md -->
<!-- moved: Semantic search -> docs/semantic_search.md -->
## Asking a question

A model behind the LiteLLM gateway (`llm_gateway.reader_model`) reads each message into a form
(what it asks for, which table columns, which filters, whether it is about the user's slag);
fixed rules then run the similar-slags tool, the lookup tool and paper search as needed, and
package their results as cited evidence for the answer model.

```bash
uv run ask "What 28-day strength do concretes with 20% BOF slag reach?"
uv run ask "How reactive is my slag?" --profile my_slag.json
```

`my_slag.json` holds the user's slag, e.g.
`{"steel_slag_type": "EAF", "oxides": {"cao_pct": 38, "sio2_pct": 16}, "mineral_phases": ["belite"]}`.
The command prints the form, the tools it ran and the evidence. Settings are in the
`question_routing:` section of `configs/base.yaml`; design notes are in
[docs/adr/004-question-routing.md](docs/adr/004-question-routing.md).

## Figure extraction (local)

`extract-figures` pulls the figures (plots, charts, process diagrams, micrographs) out of PDFs on
your machine. Nothing is read from or written to Drive yet.

```bash
uv run extract-figures path/to/W2114885577.pdf     # one paper
uv run extract-figures path/to/pdf_folder/          # every PDF in a folder
uv run extract-figures papers/ --out-dir /tmp/figs  # somewhere other than data/interim/figures
```

Each paper gets a folder named after its PDF, emptied first on every run so it only holds that
run's output:

- `figure_01.png`, `figure_02.png`, ...: the figures.
- `figures.json`: each figure's number, caption, page, position, type and PDF text.
- `annotated.pdf`: the paper with boxes drawn on it: thin red for every region Docling
  detected (with its type), blue for caption blocks, thick green for the figures kept
  ("Fig. N · type"). Open it to see what was found, merged or missed.

How it works:

1. Docling's layout model finds figure regions, including vector plots that aren't image files,
   and labels each one (`line_chart`, `bar_chart`, `flow_chart`, `photograph`, ...).
2. Cleanup matches each figure to the "Fig. N" caption below, beside or above it, splits regions
   that hold two stacked figures, and drops logos, icons and small uncaptioned images.
3. PyMuPDF renders each region from the page, so crops are sharp at any size.
For callers that already have a converted Docling document,
`detect_figures_in_document(document)` reuses the figure and caption detection without another PDF conversion. The standalone command continues to convert PDFs through `detect_figures(pdf_bytes, converter)`.


Settings: the `figure_extraction:` section of `configs/base.yaml`.

Internally, matched figures retain their caption's page and bounding box in
`Figure.caption_block`. Captions recovered from a figure's PDF text layer have text and a
number but no exact caption box. Raster-only captions cannot be recovered from that text
layer. Internal-caption recovery runs before filtering, so a recovered caption can retain a legitimate smaller figure.

`RenderedFigure` holds a crop's PNG bytes, pixel dimensions, render DPI, region text and source figure metadata for publication. These internal records do not change the current
local output layout or JSON format.

`render_figures(pdf_bytes, layout, settings)` returns these records without converting the PDF or writing files. Both standalone extraction and unified parsing reuse this function.
The standalone command still owns its local output directory and annotated PDF.

## Reading figures with Gemini (local)

`read-figures` sends local figure PNGs to Gemini on Vertex AI. This incurs model usage charges.
It accepts both unified `parsed.json` manifests and legacy standalone `figures.json` outputs.

Configure Vertex AI credentials and the environment variables described in
[.env.example](.env.example). If using your own account through Application Default
Credentials, authenticate first:

```bash
gcloud auth application-default login
```

### Read figures exported from unified parsing

Export first, then read one paper:

```bash
uv run export-parsed --out-dir data/interim/unified_parses --max-papers 1
uv run read-figures --figures-dir data/interim/unified_parses --max-papers 1
```

After inspecting the readings and reported cost, read all papers in that local directory:

```bash
uv run read-figures --figures-dir data/interim/unified_parses
```

Each reading is saved beside its source image:

```text
data/interim/unified_parses/
└── <paper_id>/
    ├── parsed.json
    └── images/
        ├── <generation>_figure_01.png
        └── <generation>_figure_01.json
```

Unified reading results include the source figure ID and image checksum. A new parse
generation uses different image filenames, so its readings do not collide with those of
previous crops. The reader verifies checksums before reading unified images.

### Legacy standalone workflow

Standalone extraction remains available for local PDFs:

```bash
uv run extract-figures data/raw/test_pdfs/
uv run read-figures --max-papers 1
```

Standalone extraction empties each paper's output folder before writing its new artifacts.
Do not point it at a directory containing unified exports or readings you want to preserve.

Both extraction and reading support `--paper-ids` followed by actual IDs. For standalone
extraction, the PDF filename stem must match the selected ID.

### Results and checks

Readings describe plot axes, series and approximate values; XRD phases; process-diagram steps;
or photo summaries. Automatic checks compare reported labels against the figure's PDF text
and check numerical values against reported axes. These checks are not proof of scientific
accuracy; raster-only figures may have no PDF text for label verification.

The command reports usage cost and a full-corpus cost projection. Inspect sample outputs
before scaling up.

Model, concurrency and pricing settings are in the `figure_reading:` section of
[configs/base.yaml](configs/base.yaml). The prompt is
[prompts/read_figure.yaml](prompts/read_figure.yaml).

`parse-pdfs` reads figures with Gemini by default and stores each reading with its figure
in `parsed.json`, next to the text, tables and page locations. Papers parsed before this
only get their unread figures re-rendered and read; Docling doesn't run again. A figure
Gemini can't read is saved unread and retried by the next run. Reading stops by itself
once the run's estimated cost reaches `figure_reading.max_run_usd` (override with
`--max-gemini-usd`) or after many failures in a row; parsing carries on, and rerunning
the same command continues. Use `--no-figure-reading` to parse without Gemini.