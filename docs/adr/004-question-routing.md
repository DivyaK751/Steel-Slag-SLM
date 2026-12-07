# 004: Read questions with a small model, route them with code

**Status:** proposed, 2026-11-23

## Context

The assistant answers from three tools: the extraction tables (lookup), the slag catalogue
(similar slags) and the paper search index. Something has to decide, for each message, which
tools to run and with what input, and then hand their results to the fine-tuned answer model.
Small models are unreliable at planning tool calls, and every answer must be traceable to the
data it came from.

## Decision

- **A model reads; code decides.** The reader model (`llm_gateway.reader_model`, reached through
  the LiteLLM gateway of ADR 005) only fills a `QuestionForm`: message type, whether the answer is values only, the
  extraction-table columns asked for, filters on columns, oxides stated in the message, whether
  it is about the user's slag, missing details and a stand-alone search query. Fixed rules in
  `agents/router.py` turn the form into tool calls, so the same form always gives the same calls.
  Each field states one fact about the message, and each tool has one trigger; there is no
  separate list of intents that could contradict the fields.
- **Columns come from the sheet definitions.** `form_columns()` lists every data column of
  sheets 1 to 8 from `data/extraction_tables.py`; a new column there can be asked about with no
  other change. The reader's output is forced to a JSON schema that lists only those columns and
  the catalogue's oxides, so it cannot invent a column.
- **Text values come from the data.** Columns with a fixed vocabulary list it. Other short text
  columns (at most `max_listed_values` distinct values) list the values the BigQuery tables
  hold now, read once per session, most common first; longer free-text columns show "(text)".
  After reading, a text filter's value is spelled as the data spells it, ignoring case; a value
  that matches nothing is looked for inside the values (`contains`) instead.
- **Routing rules:**
  - chat or off-topic: no tools; the answer model replies briefly.
  - about the user's slag, or a composition typed in the message: similar slags, then lookup on
    those slags. Typed oxides override the stored profile for that message.
  - names columns or result filters: lookup on the catalogue slags chosen by the slag-type and
    chemistry filters, keeping only rows that meet the result filters and report the
    asked-for columns. A why question whose only filters are slag type or chemistry skips
    lookup, which would otherwise return every value of those slags, unless a filter bounds an
    oxide ("more than 30% Al2O3"): the tables answer that, keeping that oxide's rows.
    A reasoning question with no filters at all also skips lookup: nothing would narrow it,
    so it would read every catalogue slag.
  - asks for an age with no column of its own (14-day strength): the nearest age's column,
    with a note, and paper search too.
  - the reader gives no valid form after one retry (the retry is told what was wrong):
    paper search with the message as typed, with a note.
  - every question (not chat or off-topic): paper search with the stand-alone query, after any
    other tools (amended 2026-12-07). The tables can't tell which study a question means, so a
    values question answered from lookup alone got rows from unrelated papers. Table values
    from fewer than `min_lookup_papers` papers, or an asked-for column with no values, add a
    note that the tables are thin.
  - an "=" filter on a chemistry oxide is a composition the user states: it moves to
    chemistry, so similar slags are found.
- **Examples are picked per message.** `prompts/read_question_examples.yaml` holds worked
  forms for every kind of message; the few closest in meaning (same embedder as paper search)
  are shown with each message. Examples are written for kinds of failure, never copied from
  an evaluation set.
- **Evidence is one cited text** (`agents/evidence_package.py`): notes to keep in mind, how well
  the similar slags match, table values with their page or table, then paper passages. Passages
  are dropped from the end to fit a length limit; table values are never cut.
- **Follow-ups** are merged with the previous form: what the follow-up names replaces the
  previous value, everything else carries over.

## Consequences

- `uv run ask "question" --profile slag.json` runs the whole path and prints the form, the tools
  and the evidence. It needs the LiteLLM gateway, BigQuery and the Drive search index.
- Lookup without a slag profile only reaches slags that are in the catalogue (slags with
  chemistry); values from papers that report no slag chemistry are found through paper search.
- The reader is not fine-tuned. Its accuracy is measured below.

## Reader choice (2026-12-07)

**Decision:** the reader is Qwen3-8B with thinking off (`llm_gateway.reader_model: qwen3-8b`).
It reads 91% of the test questions right, 5 points below Gemini 3.8 Flash (96%), and:

- costs no fee per question: it runs on our own GPU VM, while Gemini costs roughly half a US
  cent a question, more from 2027;
- is as fast (6.8 s a question against Gemini's 7.7 s);
- is an open model on a server we control, so questions and data stay in our cloud.

Every model sits behind the gateway, so switching the reader back to Gemini, or to a better
model later, is one line of `base.yaml`.

**Re-run on 2026-12-07** with the routing rules above (paper search for every question), on
the v5 prompt:

| Reader | Thinking | Passed | Seconds per question |
| --- | --- | --- | --- |
| Qwen3-8B | off | **122/134 (91.0%)** | ~6.8 |
| Qwen3-8B | on | 119/134 (88.8%) | ~9.1 |

The 42 questions that expected lookup alone now expect a paper search too. `why` (whether the
answer needs reasoning) is no longer scored on its own: with paper search always on,
values-only only decides whether a lookup runs beside it, which the tools check already scores.

**Thinking** stays off: on is less accurate and 34% slower. Both modes miss the same kinds of
question: a filter the question only implies (CEM I, ground slag, 20% of my slag), columns
left out of long multi-part questions, and filters invented for broad questions ("how can
metals be recovered?"), which add a lookup the question doesn't need.

## Reader evaluation (2026-11-30)

Scores in this section use the routing rules before 2026-12-07 and score `why` on its own.

**Test:** 134 messages (94 edge cases + the mentor's 40), each with the form and tools it should
give (`configs/reader_eval.jsonl`; run with `uv run evaluate-reader --model <name>`, plus
`--thinking` for Qwen). Only the reader and the router run; no tools. Four expectations were corrected on
2026-11-30 to match the routing rules above: v10 and ms15 (reasoning, no filter, so papers
only) and m2 and k1 ("what can I expect" is reasoning, so papers too). All scores below use
the corrected test.

| Reader | Prompt | Thinking | Passed | Seconds per question |
| --- | --- | --- | --- | --- |
| Gemini 3.8 Flash | v5 | built in | **129/134 (96.3%)** | ~7.7 |
| Gemini 3.8 Flash | v4 | built in | 128/134 (95.5%) | ~7.7 |
| Qwen3-8B | v5 | off | **121/134 (90.3%)** | ~7.5 |
| Qwen3-8B | v4 | off | 114/134 (85.1%) | ~4.5 |
| Qwen3-8B | v4 | on | 87/108 (80.6%), stopped at 108; 90/108 with thinking off | ~7.6 |

**What changed in prompt v5:** rules for an age with no column (nearest strength column, never
the notes column), total iron (`total_fe2o3_pct`), first-person questions with a stored
profile (about the user's slag), properties no column records (no properties), and filter
wording ("at least" is `>`, a named level is `=`, never several values of one column). Seven
worked examples were added for kinds the readers missed, each in its matching section
(40 in all).

**Thinking (v4 prompt):** Qwen3-8B with thinking on did no better (80.6% against 83.3% on the same 108
questions) and took 70% longer. Its misses are missing knowledge of our columns and naming
(LD slag is BOF, `> 30` against `= 30`), not reasoning, so thinking stays off.

**Still wrong with Gemini v5:** a slag statement with no question read as chat (k5), copper
slag read as off-topic (ms4), "how much CO2" read as reasoning (k3), and two questions
missing a column (mm12, ms6).
