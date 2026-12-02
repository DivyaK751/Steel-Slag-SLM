# PDF parsing

How `parse-pdfs` turns each paper's PDF into `parsed.json` (text, tables, figures) in Drive, and how to export parses for local review.

`parse-pdfs` reads paper IDs and PDF Drive links from the configured BigQuery source table.
It uses one Docling conversion to extract text, tables and figure regions, then uses PyMuPDF
to render figure regions as PNGs. Parsing does not call Gemini or modify source PDFs.

Configure credentials and environment variables as described in [.env.example](../.env.example).
The `pdf_parsing:` section of [configs/base.yaml](../configs/base.yaml) specifies the source
table and default output folder. The default Drive output folder is `_parsed`.

### Published artifacts

Each paper has its own folder and an `images/` subfolder:

```text
_parsed/
├── index.json
└── <paper_id>/
    ├── parsed.json
    └── images/
        ├── <generation>_figure_01.png
        └── <generation>_figure_02.png
```

The version-four manifest contains Markdown, tables, provenance-bearing content blocks and
figure references. References include Drive file IDs, image checksums, pixel dimensions,
render DPI, classifications, captions and page/bounding-box placements.

Text/table placements preserve their coordinate origin. Figure and matched-caption boxes
use top-left coordinates. Captions recovered from the figure's PDF text have no exact caption
placement.

Each paper has one `parsed.json` containing its current text, tables, provenance and figure
references. The root `index.json` records that file's Drive ID.

On reparse, new figure images are uploaded before `parsed.json` is replaced, then the root
index is updated. Historical JSON snapshots are not retained. These writes are not
transactional: an index-update failure can leave stale index metadata. A normal retry detects
the generation mismatch and schedules a reparse to reconcile it.

Figure images retain generation-specific filenames. Previous image generations and partial
uploads are not automatically deleted.

Previously published `parsed_<generation>.json` files are not automatically migrated or
deleted. With no publisher running, identify the snapshot referenced by the root index,
remove its unindexed `parsed.json` duplicate, and rename the indexed snapshot to `parsed.json`.
Preserve the indexed file's Drive ID. Repeat for each existing paper before resuming publication.

Run only one parser process against an output folder at a time.

### Validate in a separate Drive folder first

```bash
uv run parse-pdfs --output-folder _parsed_integration_pilot --max-papers 1
uv run export-parsed \
  --output-folder _parsed_integration_pilot \
  --out-dir data/interim/integration_pilot \
  --max-papers 1
```

Inspect the exported manifest, images and source PDF before parsing more papers. Include
scanned pages, vector charts, multipart figures and rotated/cropped pages in the pilot.

### GitHub Actions pilot

Live Drive/BigQuery testing uses the repository's configured GitHub Actions secrets.
The parsing pilot workflow explicitly passes `--output-folder _parsed_v2`, keeping its
manifests, image assets and parsing index separate from production `_parsed`.

To run it, open Actions → Parse trial PDFs → Run workflow, select the integration branch,
and set `max_papers` to `1`. Inspect the resulting `_parsed_v2` folder in Drive before
increasing the batch size.

After parsing, `parse-pdfs` updates that folder's search index
(`_search_index/_parsed_v2/_embeddings/` in the shared folder); the workflow does not call Gemini. Local unit tests, linting and
type-checking do not require the cloud credentials.


### Production parsing and migration

```bash
uv run parse-pdfs --max-papers 5
```

Repeat this command to process additional pending papers. Once the pilot is approved, omit
the limit to process all remaining pending papers:

```bash
uv run parse-pdfs
```

Successful version-three entries are automatically reparsed. Current version-four entries
are reused when their source link and parser fingerprint match. The fingerprint includes
extraction settings, parser package versions and the pipeline revision.

Additional options:

- `--reparse`: force reparsing of successful current papers.
- `--retry-skipped`: reconsider papers deliberately marked as skipped.
- `--output-folder NAME`: publish to a different Drive output folder.
- `--paper-ids W123 W456`: select actual OpenAlex IDs from the source table; the pending-paper
  limit still applies. The GitHub pilot also accepts a space-separated `paper_ids` input.

Use `--reparse` if PDF bytes change behind the same Drive link; the normal reuse path does not
download the source to detect this change. Bump `PIPELINE_REVISION` when extraction code changes
alter the output.

Conversion failures are logged and leave the paper retryable. The CLI exits unsuccessfully
when parsing failures occur. Storage errors abort the run.

Parsing accepts figure-only papers, but the text search index cannot index a paper that
produces no text/table chunks. Figure pixels and Gemini readings are not automatically
embedded. After approved production migration, rebuild the existing text search index
explicitly; ordinary indexing does not refresh papers already indexed.

To parse particular papers from the source table, add `--paper-ids W123 W456` (the "Parse trial
PDFs" workflow has a matching `paper_ids` input). On macOS, prefix the command with
`OMP_NUM_THREADS=1`: Docling's PyTorch and faiss each bundle OpenMP, and running both in one
process segfaults there.

### Unified parsing API

`build_docling_converter(include_figures=True)` enables figure classification while retaining
OCR and table structure. `parse_pdf_with_figures(pdf_bytes, converter, settings)` uses one
Docling conversion for text, tables and figure crops, returning crops in
`ParsedDocument.figures`.

`parse-pdfs` now uses the integrated parser. It publishes version-four combined manifests
containing Markdown, tables, provenance-bearing content blocks and figure image references.
The legacy `parse_pdf` API remains available but is not used by Drive publication.

Each paper retains its existing folder and images/ subfolder. A single `parsed.json` holds
the current result and is replaced on reparse; the root index references its Drive ID.
Images keep generation-specific names, and previous image generations are not automatically
deleted. JSON snapshots are not retained.

Extraction-setting or parser-version changes trigger reparsing. Use --reparse when a source
PDF changes behind the same Drive link, and --retry-skipped to reconsider deliberately
skipped papers. Run only one publisher against an output root at a time.

### Export unified parses for local review

`export-parsed` downloads the current manifest referenced by the Drive index and verifies
each PNG's checksum and pixel dimensions. It does not parse PDFs or call Gemini.

Export one paper from the production output folder:

```bash
uv run export-parsed --out-dir data/interim/unified_parses --max-papers 1
```

Export every successfully parsed paper:

```bash
uv run export-parsed --out-dir data/interim/unified_parses
```

To select papers explicitly, pass `--paper-ids` followed by actual OpenAlex IDs present in
the parsed index. Do not use placeholder IDs.

Local output has this layout:

```text
data/interim/unified_parses/
└── <paper_id>/
    ├── parsed.json
    └── images/
        ├── <generation>_figure_01.png
        └── <generation>_figure_02.png
```

The local manifest is replaced only after all referenced images are downloaded and verified.
Existing image generations and readings are retained. The exporter requires version-four
Drive manifests; migrate older parses before exporting them.
