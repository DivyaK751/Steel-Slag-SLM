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

## Guides

Each pipeline stage, in the order papers flow through them:

| Stage | Guide | Main commands |
|---|---|---|
| Find papers | [docs/paper_fetcher_setup.md](docs/paper_fetcher_setup.md) | nightly GitHub Actions job |
| Screen papers, fill abstracts | [docs/paper_screening.md](docs/paper_screening.md) | `screen-papers`, `fill-abstracts` |
| Parse PDFs | [docs/pdf_parsing.md](docs/pdf_parsing.md) | `parse-pdfs`, `export-parsed` |
| Extract and read figures | [docs/figures.md](docs/figures.md) | `extract-figures`, `read-figures` |
| Extract data to BigQuery | [docs/data_extraction.md](docs/data_extraction.md) | `extract-data`, `judge-extraction` |
| Search the papers | [docs/semantic_search.md](docs/semantic_search.md) | `build-index`, `describe-tables` |
| Route questions | [docs/adr/004-question-routing.md](docs/adr/004-question-routing.md) | `ask` |
| Chat (models, API, UI) | [docs/chat.md](docs/chat.md) | `answer`, `uvicorn backend.app:app` |

Experiments and their scores: [docs/retrieval_experiments.md](docs/retrieval_experiments.md).
Design decisions: [docs/adr/](docs/adr/).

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
