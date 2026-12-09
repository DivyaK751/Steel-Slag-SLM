# Semantic search

How the paper search index is built, searched and scored, and how tables get their descriptions.

Semantic search lets you ask a question in plain language and get back the passages from the
papers that answer it, each with its paper, section and page.

Each parsed paper is split into short passages: paragraphs, tables and figures. A figure passage
holds its caption and Gemini's reading of it (summary, plus the plotted values, XRD phases or
process steps), or just the caption until the figure has been read. An
embedding model turns each passage into numbers that capture its meaning, and the result is saved
as a search index in the shared Drive folder (`_search_index/<parsed folder>/_embeddings/`),
which anyone on the project can build or update.

A search runs in two stages. First, meaning match and keyword (BM25) match find the 5 papers
most likely to hold the answer. Then a reranker model (the team's fine-tuned bge-reranker-v2-m3,
served by the LLM gateway at `/v1/rerank`) reads the question with every passage of those papers, each with its paper's title, and orders them. Tables also carry their paper's title
in the index, since a table on its own is mostly numbers.

```bash
uv run build-index                      # add new and re-parsed papers to the index
uv run build-index --rebuild            # rebuild everything, e.g. after changing how papers are split
uv run search-index "free lime volume stability"
uv run build-index --parsed-folder _parsed_approved   # use another parsed folder (any command)

# Score search on a fixed test set, over that set's own papers
uv run evaluate-retrieval --eval-set configs/retrieval_eval_heldout.yaml \
    --papers-dir papers/ --titles titles.json
```

- Each parsed folder has its own index, under `_search_index/<parsed folder name>/`. The parsed
  folder itself is only read, so its owner does not need to share edit access.
- A paper parsed again since it was indexed (a new parse generation) has its old passages
  replaced on the next `build-index`.

- `parse-pdfs` updates the search index of the folder it parsed into once parsing is done, so
  newly parsed and re-parsed papers become searchable without a separate step. Pass
  `--skip-index` to leave the index alone.
- The reranker runs on the gateway, so searching needs `LLM_GATEWAY_URL` and `LLM_GATEWAY_KEY`
  in `.env` but no local GPU; scoring the ~400 passages of one question takes a few seconds.
  It reads at most 512 tokens of question + passage; longer passages are cut at the end.
- `evaluate-retrieval` asks a fixed set of questions with known answers and reports how often
  the answer is in the top 5, 10 and 20 results. With `--papers-dir` it searches only the papers
  the set lists (`corpus:` in its YAML), from local `<paper id>.json` files; without it, it
  searches the saved index. The test sets and their latest scores are in
  [docs/retrieval_experiments.md](retrieval_experiments.md).
- Settings are in the `embedding:` section of `configs/base.yaml`. Design notes are in
  [docs/adr/003-semantic-search-index.md](adr/003-semantic-search-index.md).

### Table descriptions

A table passage starts with its caption and Gemini's description of the table (what it
measures, column meanings and units, samples, conditions and the codes the paper defines),
then its rows. `describe-tables` writes those descriptions into each paper's `parsed.json`,
reading only that file: no PDF is downloaded or parsed again.

```bash
uv run describe-tables --paper-ids W2618057564     # try one paper first
uv run describe-tables --max-gemini-usd 20         # every parsed paper; rerun to continue
uv run describe-tables --check                     # every table described? (no Gemini, no writes)
uv run build-index --rebuild                       # then rebuild the index to use them
```

- On GitHub, run **Actions → Describe parsed tables** with no inputs filled to describe every
  parsed paper (fill `paper_ids` to try a few first). Each run describes for up to 320 minutes
  or `max_gemini_usd`, then checks every paper; while tables are left it starts the next run
  itself, up to `runs_left` more, and stops early if a run describes nothing. The last run
  passes only when every table is described. `check_only` just checks. It never runs while
  the parsing workflow does, since both rewrite `parsed.json`.
- The workflow bills Gemini to the project named in `billed_to` (else the
  `DESCRIBE_BILLED_TO` variable), never the main one: it reads that name's
  `GOOGLE_CLOUD_PROJECT_<NAME>` and `GCP_SERVICE_ACCOUNT_JSON_<NAME>` secrets and stops if
  either is missing, if the project is the main one or if the key is from another project.
  With no name it bills the main project. Setup:
  [docs/table_description_setup.md](table_description_setup.md).
- Gemini reads the table, the paper's title and section, the caption and header of the table
  an uncaptioned one continues, and the paper's paragraphs that explain it (notes, the
  paragraph before it, sentences citing it, definitions of its codes).
- Only tables without a description from the current prompt version are sent. Bump
  `version` in `prompts/describe_table.yaml` to describe every table again.
- No table is ever left out, and no unchecked Gemini text is ever stored. An answer that is
  malformed, too slow, or states a number none of its inputs print is asked again once. If
  no answer passes, it is dropped: the description holds only the table's caption and
  headers and is marked `"source": "paper"` (no `source` key means Gemini), and its passages
  stay the paper's caption and rows. Only Gemini being unreachable leaves a table for the
  next run. Settings are in `table_description:` in `configs/base.yaml`; design notes in
  [docs/adr/004-table-descriptions.md](adr/004-table-descriptions.md).
