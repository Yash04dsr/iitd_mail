#!/usr/bin/env python3
"""Convert two JSON email exports into a single Excel workbook with two sheets."""

import json
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill

import re

_ILLEGAL_XML_CHARS = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff\ufdd0-\ufdef\ufffe\uffff]"
)

HEADER_FONT = Font(bold=True, size=12)
HEADER_FILL = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
HEADER_FONT_WHITE = Font(bold=True, size=12, color="FFFFFF")
WRAP_ALIGNMENT = Alignment(wrap_text=True, vertical="top")
TOP_ALIGNMENT = Alignment(vertical="top")


def load_json(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _clean(text: str) -> str:
    return _ILLEGAL_XML_CHARS.sub("", text)


def populate_sheet(ws, records: list[dict]) -> None:
    headers = ["From", "Date", "Body"]
    for col, header in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.font = HEADER_FONT_WHITE
        cell.fill = HEADER_FILL
        cell.alignment = WRAP_ALIGNMENT

    for i, rec in enumerate(records, start=2):
        ws.cell(row=i, column=1, value=_clean(rec.get("from", ""))).alignment = TOP_ALIGNMENT
        ws.cell(row=i, column=2, value=_clean(rec.get("date", ""))).alignment = TOP_ALIGNMENT
        body = _clean(rec.get("body", ""))
        if len(body) > 32767:
            body = body[:32764] + "..."
        ws.cell(row=i, column=3, value=body).alignment = WRAP_ALIGNMENT

    ws.column_dimensions["A"].width = 40
    ws.column_dimensions["B"].width = 30
    ws.column_dimensions["C"].width = 80

    ws.auto_filter.ref = ws.dimensions
    ws.freeze_panes = "A2"


def main() -> None:
    base = Path(__file__).parent
    final_path = base / "final save.json"
    inbox_path = base / "inbox_export.json"
    output_path = base / "iitd_emails.xlsx"

    print(f"Loading {final_path.name} ...")
    final_data = load_json(str(final_path))
    print(f"  {len(final_data)} records")

    print(f"Loading {inbox_path.name} ...")
    inbox_data = load_json(str(inbox_path))
    print(f"  {len(inbox_data)} records")

    wb = Workbook()

    ws1 = wb.active
    ws1.title = "Final Save"
    populate_sheet(ws1, final_data)

    ws2 = wb.create_sheet(title="Inbox Export")
    populate_sheet(ws2, inbox_data)

    wb.save(str(output_path))
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
