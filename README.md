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

<!-- moved: Figures -> docs/figures.md -->