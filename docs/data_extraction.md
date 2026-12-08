# Data extraction

How `extract-data` fills the nine extraction tables in BigQuery with Gemini, and how prompt versions are scored and promoted.

`extract-data` sends each parsed paper's Markdown to Gemini and stores every value it reports
in nine BigQuery tables, one per data sheet of the CNS input workbook
(`steel_slag_extraction.sheet_01_scientific_literature` ... `sheet_09_citations_provenance`).
The model, prompt version and prices are in the `data_extraction:` section of
`configs/base.yaml`; the prompts are `prompts/extract_data*.yaml`.

```bash
uv run create-extraction-tables                 # once per project: create the nine tables
uv run extract-data --paper-ids W123 W456       # (re-)extract these papers
uv run extract-data --max-papers 5              # extract parsed papers that have no rows yet
uv run export-extraction                        # all nine tables -> reports/extraction/*.xlsx
```

On GitHub, the "Extract paper data" workflow takes a comma-separated list of paper IDs;
left blank, it extracts every parsed paper that has no rows yet. It then rebuilds the slag
catalogue. The nightly "Fetch papers" workflow runs it for up to `PAPERS_PER_NIGHT` papers a night
(default 10).

- A paper's old rows are replaced on every run. Each material's slag type is copied to all
  its rows; values that break a column rule (unit, allowed values, unknown material) are
  dropped and logged.
- Each fact's page is found from its excerpt, and its confidence drops from High to Medium
  when the stored value isn't printed as such (a unit conversion, for example).
- Every paper's token count and cost are logged (about $0.20 a paper with
  `gemini-3.8-flash`). The prompt (`extract_data_v10`) also gets each figure's Gemini reading
  from `parsed.json` (plotted values as a table, XRD phases, process steps), so results shown
  only in figures are extracted (confidence Low), and each table's description from
  `describe-tables` (what its columns, symbols and sample codes mean). On the 50 benchmark
  papers v10 scored the same as v9 (fill rate 0.685 vs 0.683, accuracy 0.885 vs 0.896).
- Each distinct experimental condition (replacement level, curing or carbonation time,
  dosage...) is its own row; strengths at different ages stay in one row's age columns.
- Gemini answers in rows (IDs, location and quote once per row, then its values), short
  enough for a whole paper to fit its ~65k-token output limit (thinking included) in one
  call. An answer cut off at that limit is asked for again in two parts (sheets 2-4 and 6,
  then 5, 7 and 8).
- Code: `agents/data_extractor.py`, `data/extraction_rows.py` (rules and rows),
  `data/extraction_tables.py` (table definitions) and `pipelines/extract_data.py`.

### Improving the extraction prompt

Prompt versions are scored against 50 hand-extracted papers
([human_extracted_data/](../human_extracted_data/)), split in
[configs/extraction_benchmark.yaml](../configs/extraction_benchmark.yaml) into **dev** papers
to tune on and **test** papers to grade on. Benchmark runs never touch the production tables.

```bash
# 1. Write prompts/extract_data_v<N>.yaml and set data_extraction.prompt_name to it
uv run extract-data --benchmark dev             # new run in steel_slag_extraction_runs
uv run judge-extraction --run-id <run id>       # scores -> terminal, BigQuery, xlsx
uv run judge-extraction --run-id <run id> --adjudicate  # also check disputes vs the paper
# 2. Repeat on dev until it's better; then grade it once on test
uv run extract-data --benchmark test
uv run judge-extraction --run-id <run id>
uv run promote-extraction --run-id <run id>     # copies to production only if F1 is higher
uv run compare-extraction [--split dev]         # every run's scores side by side
```

`compare-extraction` prints one line per run and saves
`reports/extraction_eval/runs_comparison.xlsx` (sheet *Runs*: overall scores and cost;
*Sheets*: scores per run and sheet), rebuilt from BigQuery each time. Compare runs of the
same split only; they score different papers otherwise.

`judge-extraction` and `compare-extraction` report **value scores** first. For each paper, sheet and value column (numbers,
fixed-vocabulary labels and conditions such as times and pressures; not free text), the
reference's values and the extracted values are matched one to one, whatever rows they are
in, numbers within 5% ([value_metrics.py](../src/steel_slag_slm/evaluation/value_metrics.py)).
Value precision is the share of extracted values in the reference, value recall the share of
reference values extracted. No model is involved, so they cost nothing, give the same result
every time and compare any two runs, whoever judged them.

Numbers in a unit column within 2% of each other count as the same value in the row and cell
scores too, so two readings of one plot (42.5 vs 43.0) agree.

`judge-extraction` (Gemini, `extraction_judge:` in `configs/base.yaml`) also pairs each sheet's
extracted rows with the reference rows; code decides empty and identical cells, and the judge
rules on the rest as match, partial (half credit) or mismatch. Per run, per sheet and per
column it reports:

| Metric | Meaning |
|---|---|
| fill rate | filled data cells / (rows × all data columns), extracted and reference |
| row recall | reference rows paired with an extracted row |
| precision | extracted values that agree with the reference |
| recall | reference values extracted correctly |
| F1 | of precision and recall; the score promotion compares |
| data accuracy | agreement where both sides filled the cell, notes columns left out (two right answers can note different details) |
| adjudicated precision | precision once values the paper supports count as right |

Provenance (sheet 9) gets fill rates only. `--adjudicate` sends each paper's extra and
mismatched values with its parsed text to the judge model, which also catches values the
reference missed. Scores are stored per cell, so `promote-extraction` compares the candidate
and the last promoted run on today's test papers, judged by the same judge model and prompt
version; re-judge the older run after changing either. Judging costs about $0.30 a paper
with `gemini-3.1-pro-preview`; repeated judging moves small sheets' scores by a few points.

The references follow the same rules as the prompt (numbers only in unit columns, one row
per condition), or Gemini is scored wrong where it is right.
`uv run python scripts/human_extraction/check_reference.py --uncleaned` lists cells to fix;
`reference_cleaned` in `human_extracted_data/status_tracker.csv` records which papers are done.
