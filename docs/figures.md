# Figures

How figures are extracted from PDFs on your machine and read with Gemini, and the checks on those readings.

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
[.env.example](../.env.example). If using your own account through Application Default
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
[configs/base.yaml](../configs/base.yaml). The prompt is
[prompts/read_figure.yaml](../prompts/read_figure.yaml).

`parse-pdfs` reads figures with Gemini by default and stores each reading with its figure
in `parsed.json`, next to the text, tables and page locations. Papers parsed before this
only get their unread figures re-rendered and read; Docling doesn't run again. A figure
Gemini can't read is saved unread and retried by the next run. Reading stops by itself
once the run's estimated cost reaches `figure_reading.max_run_usd` (override with
`--max-gemini-usd`) or after many failures in a row; parsing carries on, and rerunning
the same command continues. Use `--no-figure-reading` to parse without Gemini.
