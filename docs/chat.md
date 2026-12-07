# Chat

How the chat runs: the models behind the LiteLLM gateway, the chat API and the browser UI.

## Chat models (LiteLLM)

Every chat-time model (Gemini and Qwen) is called through the team's LiteLLM gateway, with
`GatewayClient` in `src/steel_slag_slm/llm/gateway.py`.

```bash
# in .env: LLM_GATEWAY_URL and LLM_GATEWAY_KEY (see .env.example)
uv run pytest -m integration tests/integration/test_llm_gateway_live.py  # every model, live
```

- Models and which job uses which: the `llm_gateway:` section of `configs/base.yaml`. A model
  the gateway adds is one more line under `models:`, with any extra request fields it needs.
- Models with `health_check: true` (both Qwens) are pinged with a one-token request each time
  the chat page loads (`GET /models/health`, timeout `health_check_timeout_s`); one that does not
  answer is greyed out in the Reader and Writer pickers, and a pick on it moves to one that is up.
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
[ADR 005](adr/005-chat-interface.md)). Each message is read, routed to the tools,
answered from the evidence and streamed with its citations. Startup takes about a minute (it
loads the search index from Drive and reads BigQuery); it never calls the LiteLLM gateway, so
the API starts while the gateway is down, and answers once it is back.

- While a message is answered, the API streams a status line for each step (reading, routing,
  each tool, writing) and a `process` event with the question form and each tool's results.
- The extraction sheets and the slag catalogue are read once, in the background at startup,
  and every question filters them in memory. Restart the API after promoting a new
  extraction run so the chat reads the new rows.
- `GET /stats` gives the papers and passages in the loaded index and the tables the lookup
  reads; the chat header shows them.

```bash
uv run uvicorn backend.app:app --reload --port 8765
curl -N -X POST localhost:8765/chat -H 'content-type: application/json' \
  -d '{"session_id": "'"$(uuidgen)"'", "message": "What is steel slag used for?"}'
```

The API embeds questions and reranks passages through the LLM gateway, so it needs no local
model and no torch. A server that only runs the API can install without the `indexing` group
(about 330 MB instead of 1.6 GB); the CLI commands still need the full `uv sync`:

```bash
uv sync --locked --no-dev --no-group indexing
uv run --no-sync uvicorn backend.app:app --host 0.0.0.0 --port 8765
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

- **Process tab:** once an answer is finished, a Process tab next to it shows how it was
  found: the question form, the tools in the order they ran with their times, the similar
  slags, the lookup's rows (read, considered, kept), its columns and SQL, and the paper
  passages with their scores.
- **Confidence badge:** the answer's closing confidence line shows as a green, amber or red
  badge, with its reason on hover.
- **Suggestions:** details the question left out (e.g. curing age) show under the latest
  answer; clicking one starts a follow-up in the message box.
- **Sources:** the papers an answer cites show as pills under it, the first five and then
  "+N more".
- **Chat history:** every chat is kept in the browser (IndexedDB, newest 100) and listed in
  the sidebar under Today, Yesterday, Previous 7 days and Older. Its ⋯ menu renames or
  deletes it; a reload reopens the chat that was shown.
- **Background answers:** switching chats or starting a new one never stops an answer; it keeps
  streaming into its own chat, with a spinner in the sidebar. **Stop** (the send button while
  answering) ends it and keeps the text so far. Up to three answers run at once.
- **Follow-ups after a restart:** each chat keeps its last question's form and sends it with the
  next message, so "and for BOF?" still builds on it after the API restarts.
- While the API starts, the page shows "Starting the assistant…" and loads once it is up.

## Deployment

The chat is deployed to Cloud Run as one container, the API serving the built UI:
[deploy.md](deploy.md).
