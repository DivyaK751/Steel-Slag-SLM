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

## Pipeline

Papers flow through these stages in order. Each has a full guide in `docs/`; design decisions
are in [docs/adr/](docs/adr/), search scores in
[docs/retrieval_experiments.md](docs/retrieval_experiments.md) and answer scores in
[docs/answer_evaluation.md](docs/answer_evaluation.md).

### Find papers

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

### Screen papers and fill abstracts

`screen-papers` has Gemini judge each new paper's relevance from its title, abstract and
keywords and writes the decision to the BigQuery `papers` table. `fill-abstracts` reads the
first pages of papers OpenAlex has no abstract for.

```bash
uv run screen-papers --max-papers 5 --dry-run   # log decisions, write nothing
uv run fill-abstracts --max-papers 5 --dry-run
```

Full guide: [docs/paper_screening.md](docs/paper_screening.md)

### Parse PDFs

`parse-pdfs` turns each paper's PDF into one `parsed.json` (text, tables, figure crops with
Gemini's readings) in the shared Drive folder, then updates that folder's search index.
`export-parsed` downloads parses for local review.

```bash
uv run parse-pdfs --max-papers 5
uv run export-parsed --out-dir data/interim/unified_parses --max-papers 1
```

Full guide: [docs/pdf_parsing.md](docs/pdf_parsing.md)

### Figures

`extract-figures` pulls plots, diagrams and micrographs out of local PDFs, and `read-figures`
has Gemini read their axes, values, XRD phases or process steps, with automatic checks against
the PDF text. Parsing already does both for Drive papers.

```bash
uv run extract-figures path/to/pdf_folder/
uv run read-figures --figures-dir data/interim/unified_parses --max-papers 1
```

Full guide: [docs/figures.md](docs/figures.md)

### Extract data

`extract-data` has Gemini read each parsed paper (text, figure readings, table descriptions)
and stores every reported value in nine BigQuery tables, one per sheet of the CNS input
workbook. Prompt versions are scored against 50 hand-extracted papers before promotion.

```bash
uv run extract-data --max-papers 5              # parsed papers with no rows yet
uv run judge-extraction --run-id <run id>       # score a benchmark run
uv run export-extraction                        # all nine tables -> reports/extraction/*.xlsx
```

Full guide: [docs/data_extraction.md](docs/data_extraction.md)

### Search the papers

Each parsed paper is split into passages (paragraphs, tables, figures) and embedded into a
search index in Drive. A search finds the 5 most likely papers (meaning + keyword match), then
a reranker orders their passages. `describe-tables` gives each table a Gemini description first.

```bash
uv run build-index                              # add new and re-parsed papers
uv run search-index "free lime volume stability"
```

Full guide: [docs/semantic_search.md](docs/semantic_search.md)

### Ask a question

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

### Chat

Every chat-time model (Gemini, Qwen3) is called through the team's LiteLLM gateway. The chat
API (`backend/`) reads, routes and answers each message and streams it with citations; the
chat UI (`frontend/`) shows it in the browser.

```bash
uv run uvicorn backend.app:app --reload --port 8765   # API
cd frontend && npm install && npm run dev            # UI at http://localhost:5173
```

Full guide: [docs/chat.md](docs/chat.md). Deploying it to Cloud Run: [docs/deploy.md](docs/deploy.md)
