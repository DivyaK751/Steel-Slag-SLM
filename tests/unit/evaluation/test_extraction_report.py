from pathlib import Path

from openpyxl import load_workbook

from steel_slag_slm.evaluation.extraction_report import save_workbook


def test_save_workbook_drops_control_characters_excel_cannot_store(tmp_path: Path) -> None:
    path = tmp_path / "report.xlsx"
    save_workbook(path, {"Cells": [{"value": "Tetsu-to-Hagan\x03", "count": 2}]})
    sheet = load_workbook(path)["Cells"]
    assert [cell.value for cell in sheet[2]] == ["Tetsu-to-Hagan", 2]
