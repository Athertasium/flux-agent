"""The controller's Excel workbook: Summary | Flux | Drivers | Proposed JEs | Pro-forma TB.

Every cell is a number code computed (whole rupees, debit positive) or text from the report; nothing is
recomputed by Excel formulas, so the workbook says exactly what the tests checked.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from core.formatting import inr
from output.close_view import CloseView

RUPEES = '#,##0;[Red]-#,##0'
PERCENT = '+0.0%;[Red]-0.0%'
HEADER_FILL = PatternFill("solid", fgColor="1F3A5F")
FLAG_FILL = PatternFill("solid", fgColor="FCE8D5")
BAD_FILL = PatternFill("solid", fgColor="F8D7DA")
MAX_WIDTH = 60


def _sheet(wb: Workbook, title: str, headers: Sequence[str], rows: Iterable[Sequence[Any]],
           formats: dict[str, str]) -> Worksheet:
    """A sheet with a styled, frozen header; `formats` maps a header to a number format for its column."""
    ws = wb.create_sheet(title)
    ws.append(list(headers))
    for cell in ws[1]:
        cell.font, cell.fill = Font(bold=True, color="FFFFFF"), HEADER_FILL
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    for row in rows:
        ws.append(list(row))
    for i, h in enumerate(headers, 1):
        letter = get_column_letter(i)
        for cell in ws[letter][1:]:
            if h in formats:
                cell.number_format = formats[h]
        longest = max((len(str(c.value)) for c in ws[letter] if c.value is not None), default=8)
        ws.column_dimensions[letter].width = min(MAX_WIDTH, max(10, longest + 2))
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions
    return ws


def _shade(ws: Worksheet, column: str, value: Any, fill: PatternFill) -> None:
    """Fill every row whose cell under header `column` equals `value`."""
    col = next(c.column for c in ws[1] if c.value == column)
    for row in ws.iter_rows(min_row=2):
        if row[col - 1].value == value:
            for cell in row:
                cell.fill = fill


def _summary(wb: Workbook, v: CloseView) -> None:
    ws = wb.active
    ws.title = "Summary"
    flagged_after = sum(m.flagged_after for m in v.movements.values())
    rows = [("Close", f"{v.data.curr_period} vs {v.data.prev_period}"), ("Investigated by", v.report.method),
            ("Flag rule", f"|change| >= {inr(v.t.abs)} and >= {v.t.pct:.0%} of previous (or previous = 0)"),
            ("Accounts flagged", sum(r.flagged for r in v.flux)),
            ("Correcting entries proposed", len(v.entries)),
            ("Rejected by code (invalid)", sum(not e.check.ok for e in v.entries)),
            ("Rejected by reviewer", sum(e.decision.status == "rejected" for e in v.entries)),
            ("Accepted by reviewer", sum(e.decision.status == "accepted" for e in v.entries)),
            ("Posted to pro-forma TB", len(v.posted)),
            ("Profit impact of posted entries (₹)", v.profit_impact),
            ("Accounts flagged after posting", flagged_after)]
    rows += [("Note", n) for n in v.report.notes]
    for r in rows:
        ws.append(list(r))
    ws["A1"].font = Font(bold=True)
    for row in ws.iter_rows():
        row[0].font = Font(bold=True)
        if isinstance(row[1].value, int):
            row[1].number_format = RUPEES
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 38, 80


def _flux(wb: Workbook, v: CloseView) -> None:
    labels = v.labels
    headers = ("Account", "Name", "Statement", "Basis", "Previous", "Current", "Change", "Change %", "Flagged",
               "Reason", "Label", "Explained by errors", "Change after corrections", "Flagged after")
    rows = []
    for r in sorted(v.flux, key=lambda r: (not r.flagged, -abs(r.delta))):
        a, m = labels.get(r.code), v.movements.get(r.code)
        rows.append((r.code, r.name, r.statement, r.basis, r.prev, r.curr, r.delta, r.pct,
                     "yes" if r.flagged else "", r.reason, a.label if a else "", a.explained_by_errors if a else None,
                     m.delta_after if m else r.delta, "yes" if m and m.flagged_after else ""))
    money = dict.fromkeys(("Previous", "Current", "Change", "Explained by errors", "Change after corrections"),
                          RUPEES)
    ws = _sheet(wb, "Flux", headers, rows, {**money, "Change %": PERCENT})
    _shade(ws, "Flagged", "yes", FLAG_FILL)


def _drivers(wb: Workbook, v: CloseView) -> None:
    headers = ("Account", "Name", "Driver", "Kind", "Previous", "Current", "Contribution", "Prev docs",
               "Curr docs", "Current journals")
    rows = [(b.code, b.name, d.key, d.kind, d.prev, d.curr, d.delta, d.prev_docs, d.curr_docs,
             ", ".join(d.curr_je_ids)) for b in v.bridges for d in b.drivers]
    _sheet(wb, "Drivers", headers, rows, dict.fromkeys(("Previous", "Current", "Contribution"), RUPEES))


def _entries(wb: Workbook, v: CloseView) -> None:
    names = v.names
    headers = ("Ref", "Corrects journal(s)", "Error", "Account", "Account name", "Debit", "Credit", "Confidence",
               "Valid", "Problems", "Review", "Reviewer note", "Posted", "Evidence")
    rows = [(e.ref, ", ".join(e.finding.je_ids), e.finding.type.replace("_", " "), ln.account,
             names.get(ln.account, ""), ln.debit or None, ln.credit or None, e.finding.confidence,
             "yes" if e.check.ok else "NO", "; ".join(e.check.problems), e.decision.status, e.decision.note,
             "yes" if e.posted else "", e.finding.evidence)
            for e in v.entries for ln in e.finding.proposed_entry]
    ws = _sheet(wb, "Proposed JEs", headers, rows, {"Debit": RUPEES, "Credit": RUPEES, "Confidence": "0.00"})
    _shade(ws, "Valid", "NO", BAD_FILL)


def _proforma(wb: Workbook, v: CloseView) -> None:
    adj = v.adjustments
    book = {r.code: r.closing for r in v.data.tb_curr}
    headers = ("Account", "Name", "Statement", "Closing (books)", "Adjustment Dr", "Adjustment Cr",
               "Closing (pro-forma)")
    rows = [(r.code, r.name, r.statement, book[r.code], max(adj.get(r.code, 0), 0) or None,
             max(-adj.get(r.code, 0), 0) or None, r.closing) for r in v.proforma]
    rows.append(("", "Total (must be zero)", "", sum(book.values()), sum(max(x, 0) for x in adj.values()),
                 sum(max(-x, 0) for x in adj.values()), sum(r.closing for r in v.proforma)))
    money = dict.fromkeys(headers[3:], RUPEES)
    ws = _sheet(wb, "Pro-forma TB", headers, rows, money)
    for cell in ws[ws.max_row]:
        cell.font = Font(bold=True)


def build_workbook(view: CloseView) -> Workbook:
    wb = Workbook()
    _summary(wb, view)
    _flux(wb, view)
    _drivers(wb, view)
    _entries(wb, view)
    _proforma(wb, view)
    return wb


def write_workbook(view: CloseView, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    build_workbook(view).save(path)
    return path
