"""Build the Excel sheet people use to check the answer test set against the papers.

One row per fact to confirm: which paper to open (with its Drive link), where to look, what to
search for with Ctrl+F, and the value to confirm. Checkers fill in the last three columns.

Run: uv run python scripts/answer_eval/build_check_sheet.py
"""

import re
from pathlib import Path
from typing import Any

import yaml
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from steel_slag_slm.config import CONFIGS_DIR, PROJECT_ROOT, load_gcp_settings, load_papers_table
from steel_slag_slm.data.bigquery_store import query_rows
from steel_slag_slm.data.paper_registry import build_bigquery_client

QUESTIONS_PATH = CONFIGS_DIR / "answer_eval.yaml"
OUTPUT_PATH = PROJECT_ROOT / "data" / "answer_eval" / "answer_eval_check.xlsx"

HEADER = [
    "Check #",
    "Question ID",
    "Type",
    "Question",
    "Paper ID",
    "Paper title",
    "Open paper",
    "Where to look",
    "Search for (Ctrl+F)",
    "Sentence it should be in",
    "What to confirm",
    "Number(s) to confirm",
    "Correct?",
    "Notes",
    "Checked by",
]
WIDTHS = [8, 10, 13, 45, 13, 40, 12, 16, 22, 50, 45, 16, 11, 30, 12]
ANSWER_COLUMN = "M"
SHADES = [PatternFill("solid", fgColor="FFFFFF"), PatternFill("solid", fgColor="EEF3FA")]

# A number not glued to letters, so "Al2O3" or "C2S" don't count as numbers
_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")

INSTRUCTIONS = [
    "How to check the answer test set",
    "",
    "1. Each row is one fact. Click 'Open paper' to open the PDF in Drive.",
    "2. Go to 'Where to look' and press Ctrl+F (Cmd+F on a Mac) for 'Search for'.",
    "3. Confirm the paper says what 'What to confirm' says, with the same numbers.",
    "4. Pick Yes, No or Unsure under 'Correct?'. If No, write what the paper says in Notes.",
    "5. Put your name under 'Checked by'.",
    "",
    "PDF text can differ slightly from 'Sentence it should be in' (dashes, symbols, line breaks).",
    "If the search finds nothing, try a shorter part of the sentence or just the number.",
    "Table questions marked 'catalogue' are checked by re-running a query, not in a paper.",
    "Unanswerable questions: confirm no paper answers them (optional: ask the chat).",
    "Off-topic questions (banana bread, World Cup, ...) need no check: mark them N/A.",
]


def _numbers_in(text: str) -> list[str]:
    return [n.rstrip(",") for n in _NUMBER.findall(text)]


def _source_for(fact: str, sources: list[dict[str, Any]]) -> dict[str, Any]:
    """The source whose quote holds one of the fact's numbers, else the first source."""
    for source in sources:
        if any(n in source["quote"] for n in _numbers_in(fact)):
            return source
    return sources[0]


def _search_text(fact: str, quote: str) -> str:
    """A short Ctrl+F target: a distinctive number shared with the quote, else its first words."""
    shared = [n for n in _numbers_in(fact) if len(n) >= 3 and n in quote]
    return shared[0] if shared else " ".join(quote.split()[:6])


def _paper_rows(question: dict[str, Any]) -> list[list[Any]]:
    """One row per source of the question, listing every fact that source should confirm."""
    facts_by_source: dict[int, list[str]] = {}
    for fact in question["key_facts"]:
        source = _source_for(fact, question["sources"])
        facts_by_source.setdefault(question["sources"].index(source), []).append(fact)
    rows = []
    for position, facts in sorted(facts_by_source.items()):
        source = question["sources"][position]
        numbers = [n for fact in facts for n in _numbers_in(fact)]
        rows.append(
            [
                source["paper_id"],
                source["location"],
                _search_text(" ".join(facts), source["quote"]),
                source["quote"],
                "\n".join(f"• {fact}" for fact in facts),
                ", ".join(numbers),
            ]
        )
    return rows


def _expected_paper_rows(question: dict[str, Any]) -> list[list[Any]]:
    hint = question["look_for"]
    return [
        [p["paper_id"], "tables with this value", hint, "", f"{hint} = {p['value']}", p["value"]]
        for p in question["expected_papers"]
    ]


def _no_paper_rows(question: dict[str, Any]) -> list[list[Any]]:
    if question["type"] == "table":  # comparisons of catalogue averages
        where = "slag catalogue (all papers)"
        facts = question["key_facts"]
        numbers = ", ".join(n for fact in facts for n in _numbers_in(fact))
        return [["catalogue", where, "", "", "\n".join(f"• {fact}" for fact in facts), numbers]]
    what = "No paper answers this; the system should say so. " + "; ".join(question["key_facts"])
    return [["none", "not in any paper", "", "", what, ""]]


def _fact_rows(question: dict[str, Any]) -> list[list[Any]]:
    """Paper ID, where to look, search text, sentence, what to confirm, numbers: one per fact."""
    if question.get("expected_papers"):
        return _expected_paper_rows(question)
    if question["sources"]:
        return _paper_rows(question)
    return _no_paper_rows(question)


def _read_papers(paper_ids: set[str]) -> dict[str, dict[str, Any]]:
    """Title and Drive link of each paper, from the papers registry."""
    gcp = load_gcp_settings()
    client = build_bigquery_client(gcp.project, gcp.credentials_file)
    rows = query_rows(
        client,
        f"SELECT openalex_id, title, drive_link FROM `{load_papers_table()}`"
        " WHERE openalex_id IN UNNEST(@ids)",
        {"ids": sorted(paper_ids)},
    )
    return {row["openalex_id"]: row for row in rows}


def _write_checks(sheet: Any, questions: list[dict[str, Any]], papers: dict[str, Any]) -> None:
    sheet.append(HEADER)
    check_number = 0
    for index, question in enumerate(questions):
        for paper_id, where, search, sentence, what, numbers in _fact_rows(question):
            check_number += 1
            paper = papers.get(paper_id, {})
            sheet.append(
                [
                    check_number,
                    question["id"],
                    question["type"],
                    question["question"],
                    paper_id,
                    paper.get("title") or "",
                    "open" if paper.get("drive_link") else "",
                    where,
                    search,
                    sentence,
                    what,
                    numbers,
                ]
            )
            row = sheet.max_row
            if paper.get("drive_link"):
                sheet[f"G{row}"].hyperlink = paper["drive_link"]
                sheet[f"G{row}"].font = Font(color="0563C1", underline="single")
            for cell in sheet[row]:
                cell.fill = SHADES[index % 2]  # alternate shading per question
                cell.alignment = Alignment(wrap_text=True, vertical="top")


def _format(sheet: Any) -> None:
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F4E78")
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    for column, width in zip("ABCDEFGHIJKLMNO", WIDTHS, strict=True):
        sheet.column_dimensions[column].width = width
    sheet.freeze_panes = "E2"
    sheet.auto_filter.ref = sheet.dimensions
    answers = DataValidation(type="list", formula1='"Yes,No,Unsure,N/A"', allow_blank=True)
    sheet.add_data_validation(answers)
    answers.add(f"{ANSWER_COLUMN}2:{ANSWER_COLUMN}{sheet.max_row}")


def build_check_sheet(questions_path: Path, output_path: Path) -> int:
    """Write the check workbook and return how many checks it lists."""
    questions = yaml.safe_load(questions_path.read_text())["questions"]
    paper_ids = {row[0] for q in questions for row in _fact_rows(q)} - {"none", "catalogue"}
    papers = _read_papers(paper_ids)

    workbook = Workbook()
    guide = workbook.create_sheet("How to check", 0)
    workbook.remove(workbook.worksheets[1])  # the default empty sheet
    for line in INSTRUCTIONS:
        guide.append([line])
    guide["A1"].font = Font(bold=True, size=14)
    guide.column_dimensions["A"].width = 100

    checks = workbook.create_sheet("Checks")
    _write_checks(checks, questions, papers)
    _format(checks)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output_path)
    return int(checks.max_row) - 1


if __name__ == "__main__":
    count = build_check_sheet(QUESTIONS_PATH, OUTPUT_PATH)
    print(f"Wrote {count} checks to {OUTPUT_PATH}")
