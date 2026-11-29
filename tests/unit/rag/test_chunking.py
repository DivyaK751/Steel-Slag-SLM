import pytest

from steel_slag_slm.rag.chunking import (
    build_chunks,
    clean_lines,
    figure_texts,
    pack_paragraphs,
    passage_for_embedding,
    passage_for_reranking,
    table_texts,
    text_without_description,
)
from steel_slag_slm.rag.token_budget import TokenBudget
from steel_slag_slm.schemas import (
    Chunk,
    ContentPlacement,
    FigureReading,
    PaperFigure,
    ParsedContentBlock,
    ParsedPaper,
    ProcessFlow,
    ProcessStep,
    TableColumn,
    TableDescription,
    TableTerm,
)

MARKDOWN = """Journal header line
## Introduction

Steel slag is a by-product of steelmaking. It is used in cement.

<!-- image -->

Journal header line

## Results

Free lime causes volume expansion.
Table 1. Composition
| Oxide | CaO |
|-------|-----|
| BOFS | 50 |

Fig. 1. Process outline

Journal header line
"""

TABLE = "Table 1. Composition\n| Oxide | CaO |\n|-------|-----|\n| BOFS | 50 |"
COMPACT_TABLE = "Table 1. Composition\n| Oxide | CaO |\n| BOFS | 50 |"


def _paper(markdown: str = MARKDOWN, tables: tuple[str, ...] = (TABLE,)) -> ParsedPaper:
    return ParsedPaper(openalex_id="W1", markdown=markdown, tables=tables)


def test_clean_lines_drops_placeholders_and_repeated_running_lines() -> None:
    cleaned = clean_lines(MARKDOWN)
    assert "<!-- image -->" not in cleaned
    assert "Journal header line" not in cleaned
    assert "## Results" in cleaned


def test_clean_lines_keeps_a_running_line_that_appears_fewer_than_three_times() -> None:
    cleaned = clean_lines("Short note\n\nSome text\n\nShort note\n")
    assert cleaned.count("Short note") == 2


def test_build_chunks_tags_each_chunk_with_its_section() -> None:
    chunks = build_chunks(_paper(), max_chars=800, table_max_chars=1500)
    intro = [chunk for chunk in chunks if chunk.kind == "text" and chunk.section == "Introduction"]

    assert [chunk.text for chunk in intro] == [
        "Steel slag is a by-product of steelmaking. It is used in cement."
    ]
    assert any(chunk.section == "Results" and "Free lime" in chunk.text for chunk in chunks)


def test_build_chunks_keeps_tables_whole_and_in_their_section() -> None:
    chunks = build_chunks(_paper(), max_chars=800, table_max_chars=1500)
    (table,) = [chunk for chunk in chunks if chunk.kind == "table"]
    assert table.text == COMPACT_TABLE
    assert table.section == "Results"


def test_markdown_captions_become_caption_only_figure_chunks() -> None:
    chunks = build_chunks(_paper(), max_chars=800, table_max_chars=1500)
    (caption,) = [chunk for chunk in chunks if chunk.kind == "figure"]
    assert caption.text == "Fig. 1. Process outline"
    assert caption.section == "Results"


def test_build_chunks_numbers_positions_in_reading_order() -> None:
    chunks = build_chunks(_paper(), max_chars=800, table_max_chars=1500)
    assert [chunk.position for chunk in chunks] == list(range(len(chunks)))
    assert [chunk.kind for chunk in chunks][-2:] == ["table", "figure"]


def test_build_chunks_keeps_text_within_the_size_limit() -> None:
    long_paragraph = " ".join(["Cement."] * 200)  # short sentences can be packed
    chunks = build_chunks(_paper(markdown=f"## A\n\n{long_paragraph}\n"), 100, 1500)
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 100 for chunk in chunks)


def test_build_chunks_rejects_non_positive_sizes() -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        build_chunks(_paper(), max_chars=0, table_max_chars=1500)


def test_pack_paragraphs_joins_short_paragraphs_up_to_the_limit() -> None:
    packed = pack_paragraphs([("aaa", ()), ("bbb", ()), ("ccc", ())], max_chars=7)
    assert packed == [("aaa bbb", ()), ("ccc", ())]


def test_pack_paragraphs_gives_a_passage_the_union_of_its_pages() -> None:
    packed = pack_paragraphs([("aaa", (2,)), ("bbb", (3, 2))], max_chars=800)
    assert packed == [("aaa bbb", (2, 3))]


DESCRIPTION = TableDescription(
    summary="Oxide composition of BOF slag (BOFS) measured by XRF.",
    columns=[{"label": "CaO", "meaning": "calcium oxide content", "unit": "wt.%"}],
    terms=[TableTerm(term="BOFS", meaning="basic oxygen furnace slag")],
    synonyms=["chemical composition"],
)


def test_table_texts_compact_a_short_table_into_one_piece() -> None:
    assert table_texts(TABLE, None, max_chars=1000) == [COMPACT_TABLE]


def test_table_texts_drop_blank_lines_between_rows_and_notes() -> None:
    table = "Table 1. Oxides\n\n| Oxide | SS |\n|---|---|\n| CaO | 38.9 |\n\na XRF results."

    assert table_texts(table, None, max_chars=1000) == [
        "Table 1. Oxides\n| Oxide | SS |\n| CaO | 38.9 |\na XRF results."
    ]


def test_table_texts_put_the_description_between_caption_and_rows() -> None:
    (piece,) = table_texts(TABLE, DESCRIPTION, max_chars=1000)

    assert piece == (
        "Table 1. Composition\n"
        "Oxide composition of BOF slag (BOFS) measured by XRF.\n"
        "Columns: CaO: calcium oxide content [wt.%]\n"
        "Terms: BOFS: basic oxygen furnace slag\n"
        "Also called: chemical composition\n"
        "| Oxide | CaO |\n"
        "| BOFS | 50 |"
    )


def test_table_texts_repeat_caption_description_and_header_in_every_piece() -> None:
    rows = "\n".join(f"| row {i} | {'x' * 40} |" for i in range(10))
    table = f"Table 9. Long\n\n|  A | B |\n|---|---|\n{rows}"
    summary = TableDescription(summary="Long values.")

    pieces = table_texts(table, summary, max_chars=200)

    assert len(pieces) > 1
    for piece in pieces:
        assert piece.startswith("Table 9. Long\nLong values.\n| A | B |\n| row")
    assert "row 9" in pieces[-1]


WORDS = TokenBudget(count=lambda text: len(text.split()), max_tokens=16)


def test_table_texts_split_a_table_that_passes_the_token_budget() -> None:
    rows = "\n".join(f"| m{i} | {i} |" for i in range(4))
    table = f"Table 3. Mixes\n| Mix | UCS |\n{rows}"

    pieces = table_texts(table, None, max_chars=1500, tokens=WORDS)

    assert all(WORDS.fits(piece) for piece in pieces)
    assert pieces == [
        "Table 3. Mixes\n| Mix | UCS |\n| m0 | 0 |",
        "Table 3. Mixes\n| Mix | UCS |\n| m1 | 1 |",
        "Table 3. Mixes\n| Mix | UCS |\n| m2 | 2 |",
        "Table 3. Mixes\n| Mix | UCS |\n| m3 | 3 |",
    ]


def test_table_texts_keep_prose_misread_as_a_table_as_one_passage_within_the_budget() -> None:
    prose = " ".join(["Bauxite is a sedimentary rock rich in alumina."] * 4)
    table = f"| {prose} |\n" + "\n".join(f"| more prose in row {i} |" for i in range(5))

    pieces = table_texts(table, None, max_chars=1500, tokens=WORDS)

    assert len(pieces) == 1  # not one copy of the header per row
    assert WORDS.fits(pieces[0]) and pieces[0].startswith("| Bauxite") and pieces[0].endswith("…")


def test_build_chunks_keeps_table_chunks_within_the_token_budget() -> None:
    long_table = TABLE + "".join(f"\n| row{i} | {i} |" for i in range(6))
    paper = _block_paper([_block("table", long_table, kind="table")])

    chunks = build_chunks(paper, 800, 1500, table_tokens=WORDS)

    assert len(chunks) > 1 and all(WORDS.fits(chunk.text) for chunk in chunks)


def test_table_texts_keep_the_summary_but_drop_description_lines_past_half_the_budget() -> None:
    wordy = DESCRIPTION.model_copy(update={"samples": ["sample " * 30]})

    (piece,) = table_texts(TABLE, wordy, max_chars=400)

    assert "Oxide composition of BOF slag" in piece
    assert "Samples:" not in piece
    assert "Also called: chemical composition" in piece  # a shorter later line still fits


def test_tables_carry_the_paper_title_for_search_and_every_chunk_does_for_reranking() -> None:
    table = Chunk("W1", "table", "2. Materials", "| CaO | 10.6 |", 0, paper_title="BOF study")
    text = Chunk("W1", "text", "2. Materials", "The slag was ground.", 1, paper_title="BOF study")
    assert passage_for_embedding(table) == "BOF study\n2. Materials\n| CaO | 10.6 |"
    assert passage_for_embedding(text) == "2. Materials\nThe slag was ground."
    assert passage_for_reranking(text) == "BOF study\n2. Materials\nThe slag was ground."


def test_paper_selection_skips_table_descriptions_but_the_reranker_reads_them() -> None:
    paper = ParsedPaper(
        openalex_id="W1",
        markdown="",
        tables=(),
        content_blocks=(_block("table", TABLE, kind="table"), _block("text", "Body text.")),
        table_descriptions={0: DESCRIPTION},
    )

    table, text = build_chunks(paper, 800, 1500)

    assert table.description_lines == (
        "Oxide composition of BOF slag (BOFS) measured by XRF.",
        "Columns: CaO: calcium oxide content [wt.%]",
        "Terms: BOFS: basic oxygen furnace slag",
        "Also called: chemical composition",
    )
    assert passage_for_embedding(table) == "Table 1. Composition\n| Oxide | CaO |\n| BOFS | 50 |"
    assert passage_for_reranking(table) == table.text
    assert text_without_description(table) == "Table 1. Composition\n| Oxide | CaO |\n| BOFS | 50 |"
    assert text.description_lines == ()
    assert text_without_description(text) == text.text


def test_passage_for_embedding_puts_the_section_first() -> None:
    chunk = Chunk(paper_id="W1", kind="text", section="Results", text="Free lime", position=0)
    assert passage_for_embedding(chunk) == "Results\nFree lime"
    assert passage_for_embedding(Chunk("W1", "text", "", "Free lime", 0)) == "Free lime"


def _block(label: str, text: str, pages: tuple[int, ...] = (1,), kind: str = "text"):
    placements = tuple(
        ContentPlacement(
            page_number=page, bbox=(0.0, 0.0, 1.0, 1.0), coordinate_origin="BOTTOMLEFT"
        )
        for page in pages
    )
    return ParsedContentBlock(kind=kind, label=label, text=text, placements=placements)


def _block_paper(blocks: list[ParsedContentBlock]) -> ParsedPaper:
    return ParsedPaper(openalex_id="W1", markdown="", tables=(), content_blocks=tuple(blocks))


def test_block_chunks_take_sections_from_section_headers_and_keep_pages() -> None:
    blocks = [
        _block("section_header", "Introduction"),
        _block("text", "Steel slag is used in cement.", pages=(1,)),
        _block("section_header", "Results"),
        _block("text", "Free lime causes expansion.", pages=(2,)),
    ]
    chunks = build_chunks(_block_paper(blocks), max_chars=800, table_max_chars=1500)
    assert [(c.section, c.text, c.pages) for c in chunks] == [
        ("Introduction", "Steel slag is used in cement.", (1,)),
        ("Results", "Free lime causes expansion.", (2,)),
    ]


def test_block_chunks_merge_the_pages_of_packed_blocks() -> None:
    blocks = [_block("text", "aaa", pages=(3,)), _block("text", "bbb", pages=(4,))]
    chunks = build_chunks(_block_paper(blocks), max_chars=800, table_max_chars=1500)
    assert [(c.text, c.pages) for c in chunks] == [("aaa bbb", (3, 4))]


def test_block_chunks_skip_page_headers_and_footers() -> None:
    blocks = [
        _block("page_header", "Journal header"),
        _block("text", "Body text"),
        _block("page_footer", "3"),
    ]
    chunks = build_chunks(_block_paper(blocks), max_chars=800, table_max_chars=1500)
    assert [c.text for c in chunks] == ["Body text"]


def test_block_tables_keep_their_section_and_pages() -> None:
    blocks = [
        _block("section_header", "Results"),
        _block("table", TABLE, pages=(5,), kind="table"),
    ]
    chunks = build_chunks(_block_paper(blocks), max_chars=800, table_max_chars=1500)
    (table,) = [c for c in chunks if c.kind == "table"]
    assert (table.text, table.section, table.pages) == (COMPACT_TABLE, "Results", (5,))


def test_block_tables_lead_with_the_description_of_their_own_block() -> None:
    other = "Table 2. Strength\n| Mix | UCS |\n|---|---|\n| M1 | 40 |"
    blocks = [
        _block("table", TABLE, kind="table"),
        _block("text", "Body text."),
        _block("table", other, kind="table"),
    ]
    paper = ParsedPaper(
        openalex_id="W1",
        markdown="",
        tables=(),
        content_blocks=tuple(blocks),
        table_descriptions={2: TableDescription(summary="Strength of the mixes.")},
    )

    tables = [c.text for c in build_chunks(paper, 800, 1500) if c.kind == "table"]

    assert tables == [
        COMPACT_TABLE,
        "Table 2. Strength\nStrength of the mixes.\n| Mix | UCS |\n| M1 | 40 |",
    ]


def test_a_caption_block_without_a_parsed_figure_is_a_caption_only_figure_chunk() -> None:
    blocks = [_block("caption", "Fig. 2. Setup", pages=(6,))]
    chunks = build_chunks(_block_paper(blocks), max_chars=800, table_max_chars=1500)
    assert [(c.kind, c.text, c.pages) for c in chunks] == [("figure", "Fig. 2. Setup", (6,))]


def test_papers_without_blocks_fall_back_to_markdown_with_no_pages() -> None:
    chunks = build_chunks(_paper(), max_chars=800, table_max_chars=1500)
    assert chunks
    assert all(chunk.pages == () for chunk in chunks)


def test_a_title_header_is_body_text_not_a_section() -> None:
    blocks = [
        _block("section_header", "EAF slag influence on concrete"),
        _block("text", "Graduation thesis No.: 142/B-GR"),
    ]
    (chunk,) = build_chunks(_block_paper(blocks), max_chars=800, table_max_chars=1500)
    assert chunk.section == ""
    assert chunk.text == "EAF slag influence on concrete Graduation thesis No.: 142/B-GR"


def test_numbered_and_standard_headers_start_sections() -> None:
    blocks = [
        _block("section_header", "3.2. Utilization for road construction"),
        _block("text", "Road text."),
        _block("section_header", "Results"),
        _block("text", "Results text."),
    ]
    chunks = build_chunks(_block_paper(blocks), max_chars=800, table_max_chars=1500)
    assert [(c.section, c.text) for c in chunks] == [
        ("3.2. Utilization for road construction", "Road text."),
        ("Results", "Results text."),
    ]


def test_publisher_and_repository_notices_are_dropped() -> None:
    blocks = [
        _block("text", "ACCEPTED MANUSCRIPT"),
        _block("text", "Digital repository of the faculty, archiving date 15-10-2014"),
        _block("text", "Body text about steel slag."),
    ]
    chunks = build_chunks(_block_paper(blocks), max_chars=800, table_max_chars=1500)
    assert [c.text for c in chunks] == ["Body text about steel slag."]


def test_long_section_titles_are_cut_to_the_cap() -> None:
    long_title = "2 " + "Kinetics of aqueous leaching " * 10
    blocks = [_block("section_header", long_title), _block("text", "Text.")]
    (chunk,) = build_chunks(_block_paper(blocks), max_chars=800, table_max_chars=1500)
    assert len(chunk.section) <= 150


def test_body_text_that_starts_with_fig_stays_text_when_the_parser_says_text() -> None:
    blocks = [_block("text", "Fig 1 shows some of the important relationships.")]
    (chunk,) = build_chunks(_block_paper(blocks), max_chars=800, table_max_chars=1500)
    assert chunk.kind == "text"


def test_long_paragraphs_break_at_sentence_ends_not_inside_sentences() -> None:
    sentences = [f"Sentence number {i} about steel slag carbonation." for i in range(12)]
    blocks = [_block("text", " ".join(sentences))]
    chunks = build_chunks(_block_paper(blocks), max_chars=150, table_max_chars=1500)
    assert len(chunks) > 1
    assert all(c.text.endswith(".") for c in chunks)
    assert all(c.text[:1].isupper() for c in chunks)


def test_a_sentence_split_across_blocks_is_joined_back() -> None:
    blocks = [
        _block("text", "The steel slag is rich in calcium", pages=(1,)),
        _block("text", "oxide and used as aggregate.", pages=(2,)),
    ]
    (chunk,) = build_chunks(_block_paper(blocks), max_chars=800, table_max_chars=1500)
    assert chunk.text == "The steel slag is rich in calcium oxide and used as aggregate."
    assert chunk.pages == (1, 2)


def test_blocks_are_not_joined_when_the_next_one_starts_a_new_sentence() -> None:
    blocks = [
        _block("text", "The steel slag is rich in calcium oxide"),
        _block("text", "Another paragraph begins here."),
    ]
    chunks = build_chunks(_block_paper(blocks), max_chars=800, table_max_chars=1500)
    assert len(chunks) == 1
    assert chunks[0].text.startswith("The steel slag is rich in calcium oxide Another")


def test_licence_text_is_dropped() -> None:
    blocks = [
        _block(
            "text", "This is an open access article distributed under the terms of the Creative"
        ),
        _block("text", "Body text about slag."),
    ]
    chunks = build_chunks(_block_paper(blocks), max_chars=800, table_max_chars=1500)
    assert [c.text for c in chunks] == ["Body text about slag."]


def test_a_sentence_resumed_after_a_table_is_joined_back() -> None:
    blocks = [
        _block("text", "The slag is rich in calcium", pages=(1,)),
        _block("table", TABLE, pages=(2,), kind="table"),
        _block("text", "oxide and used as aggregate.", pages=(3,)),
    ]
    chunks = build_chunks(_block_paper(blocks), max_chars=800, table_max_chars=1500)
    text_chunks = [c for c in chunks if c.kind == "text"]
    assert [c.text for c in text_chunks] == [
        "The slag is rich in calcium oxide and used as aggregate."
    ]
    assert [c.kind for c in chunks] == ["table", "text"]


def test_an_unfinished_sentence_moves_to_the_start_of_the_next_chunk() -> None:
    from steel_slag_slm.rag.chunking import _carry_unfinished_sentences

    pieces = [
        ("text", "S", "Alpha is short. Gamma runs on in the", ()),
        ("text", "S", "utilisation of slag.", ()),
    ]
    assert _carry_unfinished_sentences(pieces) == [
        ("text", "S", "Alpha is short.", ()),
        ("text", "S", "Gamma runs on in the utilisation of slag.", ()),
    ]


def test_soft_hyphens_from_line_breaks_are_removed() -> None:
    blocks = [_block("text", "The steel slag produc\u00ad tion is large.")]
    (chunk,) = build_chunks(_block_paper(blocks), max_chars=800, table_max_chars=1500)
    assert chunk.text == "The steel slag production is large."


def test_table_of_contents_is_dropped() -> None:
    blocks = [
        _block("text", "Kazalo vsebine 1 Uvod ........ 3 2 Results ........ 7"),
        _block("text", "Body text."),
    ]
    chunks = build_chunks(_block_paper(blocks), max_chars=800, table_max_chars=1500)
    assert [c.text for c in chunks] == ["Body text."]


def test_administrative_and_peer_review_text_is_dropped() -> None:
    blocks = [_block("text", "FOR PEER REVIEW ONLY"), _block("text", "Body text.")]
    chunks = build_chunks(_block_paper(blocks), max_chars=800, table_max_chars=1500)
    assert [c.text for c in chunks] == ["Body text."]


def test_repeated_text_in_a_paper_is_kept_once() -> None:
    blocks = [_block("text", "Same passage here."), _block("text", "Same passage here.")]
    chunks = build_chunks(_block_paper(blocks), max_chars=800, table_max_chars=1500)
    assert [c.text for c in chunks] == ["Same passage here."]


def test_a_figure_caption_is_linked_to_text_that_mentions_the_figure() -> None:
    blocks = [
        _block("text", "The microstructure is shown in Fig. 2 for both slags."),
        _block("caption", "Fig. 2. Microstructure of the slag.", kind="text"),
    ]
    chunks = build_chunks(_block_paper(blocks), max_chars=800, table_max_chars=1500)
    text_chunk = next(c for c in chunks if c.kind == "text" and "Fig. 2" in c.text)
    assert text_chunk.figure_captions == ("Fig. 2. Microstructure of the slag.",)
    assert "Fig. 2. Microstructure of the slag." in passage_for_embedding(text_chunk)


def test_a_contents_list_read_as_a_table_is_dropped() -> None:
    dots = "." * 40
    contents = f"| Uvod {dots} | 3 |\n| Results {dots} | 7 |"
    blocks = [_block("table", contents, kind="table"), _block("text", "Body text.")]
    chunks = build_chunks(_block_paper(blocks), max_chars=800, table_max_chars=1500)
    assert [c.text for c in chunks] == ["Body text."]


def test_a_numbered_heading_inside_body_text_starts_its_own_section() -> None:
    blocks = [
        _block("section_header", "3.4. Thermodynamic Simulation"),
        _block("text", "4. Conclusions LCC-SP presented a model."),
    ]
    chunks = build_chunks(_block_paper(blocks), max_chars=800, table_max_chars=1500)
    assert [(c.section, c.text) for c in chunks] == [
        ("4. Conclusions", "LCC-SP presented a model."),
    ]


def test_captions_in_other_languages_are_linked() -> None:
    blocks = [
        _block("text", "Mikrostruktura je prikazana na Slika 1 za oba vzorca."),
        _block("caption", "Slika 1. Mikrostruktura žlindre.", kind="text"),
    ]
    chunks = build_chunks(_block_paper(blocks), max_chars=800, table_max_chars=1500)
    text_chunk = next(c for c in chunks if c.kind == "text" and "Slika 1" in c.text)
    assert text_chunk.figure_captions == ("Slika 1. Mikrostruktura žlindre.",)


def test_short_affiliation_lines_on_the_first_pages_are_dropped() -> None:
    blocks = [
        _block("text", "Faculty of Civil Engineering, University of Ljubljana, Slovenia"),
        _block("text", "Body text about the slag."),
    ]
    chunks = build_chunks(_block_paper(blocks), max_chars=800, table_max_chars=1500)
    assert [c.text for c in chunks] == ["Body text about the slag."]


FTIR = FigureReading(
    figure_type="data_plot",
    summary="FTIR spectrum of EAF steel slags.",
    columns=[
        TableColumn(label="Wave numbers", unit="cm⁻¹", source="x_axis"),
        TableColumn(label="Transmittance", unit="%", source="y_axis"),
    ],
    rows=[["476.82", "27.6"], ["873.43", "7.7"]],
)


def _figure(number: str | None = "2", reading: FigureReading | None = FTIR) -> PaperFigure:
    return PaperFigure(number, f"Fig. {number}. FTIR spectra of EAF slags.", (5,), reading)


def test_a_read_plot_lists_caption_summary_columns_and_values() -> None:
    (text,) = figure_texts(_figure(), max_chars=1500)
    assert text.splitlines() == [
        "Fig. 2. FTIR spectra of EAF slags.",
        "FTIR spectrum of EAF steel slags.",
        "Values read from the figure (approximate):",
        "Wave numbers (cm⁻¹) | Transmittance (%)",
        "476.82 | 27.6",
        "873.43 | 7.7",
    ]


def test_a_long_plot_is_split_and_every_piece_repeats_caption_and_columns() -> None:
    rows = [[str(x), "1.0"] for x in range(60)]
    texts = figure_texts(_figure(reading=FTIR.model_copy(update={"rows": rows})), max_chars=300)
    assert len(texts) > 1
    assert all(t.startswith("Fig. 2.") and "Wave numbers (cm⁻¹)" in t for t in texts)
    assert all(len(t) <= 300 for t in texts)
    assert sum(t.count("| 1.0") for t in texts) == 60


def test_a_process_diagram_lists_its_steps_and_arrows_by_label() -> None:
    reading = FigureReading(
        figure_type="process_diagram",
        summary="Slag treatment.",
        steps=[
            ProcessStep(id="s1", label="Crushing"),
            ProcessStep(id="s2", label="Carbonation", conditions=["20% CO2", "2 h"]),
        ],
        flows=[ProcessFlow(source="s1", target="s2", label="fines")],
    )
    (text,) = figure_texts(_figure(reading=reading), max_chars=1500)
    assert "Step: Carbonation (20% CO2; 2 h)" in text
    assert "Crushing -> Carbonation (fines)" in text


def test_a_figure_not_read_yet_is_its_caption_alone() -> None:
    assert figure_texts(_figure(reading=None), max_chars=1500) == [
        "Fig. 2. FTIR spectra of EAF slags."
    ]


def test_a_caption_block_becomes_its_figures_chunk_with_the_reading() -> None:
    blocks = [
        _block("section_header", "3. Results"),
        _block("caption", "Fig. 2. FTIR spectra of EAF slags.", pages=(5,)),
    ]
    paper = ParsedPaper("W1", "", (), content_blocks=tuple(blocks), figures=(_figure(),))
    chunks = build_chunks(paper, max_chars=800, table_max_chars=1500)
    (figure,) = chunks
    assert (figure.kind, figure.section, figure.pages) == ("figure", "3. Results", (5,))
    assert "476.82 | 27.6" in figure.text


def test_a_figure_whose_caption_is_not_in_the_text_flow_comes_after_the_paper() -> None:
    blocks = [_block("text", "Body text about the slag.")]
    paper = ParsedPaper("W1", "", (), content_blocks=tuple(blocks), figures=(_figure(),))
    chunks = build_chunks(paper, max_chars=800, table_max_chars=1500)
    assert [c.kind for c in chunks] == ["text", "figure"]


def test_a_repeated_caption_of_a_placed_figure_adds_no_chunk() -> None:
    caption = "Fig. 2. FTIR spectra of EAF slags."
    blocks = [_block("caption", caption), _block("caption", caption)]
    paper = ParsedPaper("W1", "", (), content_blocks=tuple(blocks), figures=(_figure(),))
    chunks = build_chunks(paper, max_chars=800, table_max_chars=1500)
    assert [c.kind for c in chunks] == ["figure"]


def test_text_that_mentions_a_read_figure_is_linked_to_its_caption_only() -> None:
    blocks = [
        _block("text", "The spectra in Fig. 2 show carbonate bands."),
        _block("caption", "Fig. 2. FTIR spectra of EAF slags."),
    ]
    paper = ParsedPaper("W1", "", (), content_blocks=tuple(blocks), figures=(_figure(),))
    chunks = build_chunks(paper, max_chars=800, table_max_chars=1500)
    text_chunk = next(c for c in chunks if c.kind == "text")
    assert text_chunk.figure_captions == ("Fig. 2. FTIR spectra of EAF slags.",)
