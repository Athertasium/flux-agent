"""Load and validate the agent's inputs: two trial balances, GL detail and the vendor master.

This is a system boundary: every file is checked, and any problem raises InputError with
all the problems found (up to a limit), not just the first.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from core.tb import TBRow

GL_COLUMNS = ("je_id", "line_id", "posting_date", "period", "source", "account_code", "account_name", "debit",
              "credit", "counterparty", "doc_no", "doc_date", "narration")
TB_COLUMNS = ("account_code", "account_name", "type", "statement", "opening_balance", "period_debit",
              "period_credit", "closing_balance")
VENDOR_COLUMNS = ("vendor_code", "vendor_name", "default_gl_account", "gst_rate", "tds_rate", "payment_terms_days")
MAX_PROBLEMS = 15


class InputError(ValueError):
    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        shown = problems[:MAX_PROBLEMS]
        more = f"\n  ... and {len(problems) - len(shown)} more" if len(problems) > len(shown) else ""
        super().__init__("Input validation failed:\n  " + "\n  ".join(shown) + more)


@dataclass(frozen=True)
class GLLine:
    je_id: str
    line_id: str
    posting_date: date
    period: str
    source: str
    account_code: str
    account_name: str
    debit: int
    credit: int
    counterparty: str
    doc_no: str
    doc_date: date | None
    narration: str

    @property
    def net(self) -> int:
        return self.debit - self.credit


@dataclass(frozen=True)
class VendorRow:
    code: str
    name: str
    default_account: str
    gst_rate: float
    tds_rate: float
    terms_days: int


@dataclass(frozen=True)
class CloseData:
    prev_period: str
    curr_period: str
    tb_prev: tuple[TBRow, ...]
    tb_curr: tuple[TBRow, ...]
    gl: tuple[GLLine, ...]
    vendors: tuple[VendorRow, ...]

    def lines(self, account: str | None = None, period: str | None = None) -> tuple[GLLine, ...]:
        return tuple(ln for ln in self.gl if (account is None or ln.account_code == account)
                     and (period is None or ln.period == period))


def _read(path: Path, columns: tuple[str, ...], problems: list[str]) -> list[dict[str, str]]:
    if not path.is_file():
        problems.append(f"{path.name}: file not found")
        return []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in columns if c not in (reader.fieldnames or [])]
        if missing:
            problems.append(f"{path.name}: missing columns {missing}")
            return []
        return list(reader)


def _int(value: str, where: str, problems: list[str]) -> int:
    try:
        return int(value)
    except ValueError:
        problems.append(f"{where}: {value!r} is not a whole-rupee amount")
        return 0


def _date(value: str, where: str, problems: list[str]) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        problems.append(f"{where}: {value!r} is not an ISO date")
        return None


def _parse_tb(rows: list[dict[str, str]], name: str, problems: list[str]) -> tuple[TBRow, ...]:
    out = []
    for i, r in enumerate(rows, start=2):
        where = f"{name} line {i}"
        if r["statement"] not in ("BS", "PL"):
            problems.append(f"{where}: statement must be BS or PL, got {r['statement']!r}")
        row = TBRow(r["account_code"], r["account_name"], r["type"], r["statement"],
                    _int(r["opening_balance"], where, problems), _int(r["period_debit"], where, problems),
                    _int(r["period_credit"], where, problems))
        if row.closing != _int(r["closing_balance"], where, problems):
            problems.append(f"{where}: opening + debits - credits != closing for {row.code}")
        out.append(row)
    return tuple(out)


def _parse_gl(rows: list[dict[str, str]], problems: list[str]) -> tuple[GLLine, ...]:
    out = []
    for i, r in enumerate(rows, start=2):
        where = f"gl.csv line {i}"
        posting = _date(r["posting_date"], where, problems)
        ln = GLLine(r["je_id"], r["line_id"], posting or date.min, r["period"], r["source"], r["account_code"],
                    r["account_name"], _int(r["debit"], where, problems), _int(r["credit"], where, problems),
                    r["counterparty"], r["doc_no"], _date(r["doc_date"], where, problems), r["narration"])
        if ln.debit < 0 or ln.credit < 0 or (ln.debit > 0) == (ln.credit > 0):
            problems.append(f"{where}: a line needs exactly one positive side (debit or credit)")
        if posting and posting.strftime("%Y-%m") != ln.period:
            problems.append(f"{where}: posting date {posting} is outside period {ln.period}")
        out.append(ln)
    return tuple(out)


def _parse_vendors(rows: list[dict[str, str]], problems: list[str]) -> tuple[VendorRow, ...]:
    out = []
    for i, r in enumerate(rows, start=2):
        try:
            out.append(VendorRow(r["vendor_code"], r["vendor_name"], r["default_gl_account"], float(r["gst_rate"]),
                                 float(r["tds_rate"]), int(r["payment_terms_days"])))
        except ValueError:
            problems.append(f"vendors.csv line {i}: bad rate or terms")
    return tuple(out)


def _reconcile(data: CloseData, problems: list[str]) -> None:
    periods = sorted({ln.period for ln in data.gl})
    if len(periods) != 2:
        problems.append(f"gl.csv must cover exactly two periods, found {periods}")
        return
    for name, tb in (("tb_prev.csv", data.tb_prev), ("tb_curr.csv", data.tb_curr)):
        if sum(r.closing for r in tb) != 0:
            problems.append(f"{name}: closing balances do not sum to zero")
    by_je: dict[str, int] = defaultdict(int)
    activity: dict[tuple[str, str], int] = defaultdict(int)
    for ln in data.gl:
        by_je[ln.je_id] += ln.net
        activity[(ln.period, ln.account_code)] += ln.net
    problems.extend(f"gl.csv: journal {je} does not balance ({v:+,})" for je, v in by_je.items() if v)
    known = {r.code for r in data.tb_curr}
    problems.extend(f"gl.csv: account {a} not in trial balance" for _, a in activity if a not in known)
    prev_closing = {r.code: r.closing for r in data.tb_prev}
    for period, tb in ((data.prev_period, data.tb_prev), (data.curr_period, data.tb_curr)):
        for r in tb:
            if activity.get((period, r.code), 0) != r.activity:
                problems.append(f"GL {period} activity does not match TB for {r.code} {r.name}")
    for r in data.tb_curr:
        if r.opening != prev_closing.get(r.code, 0):
            problems.append(f"tb_curr opening != tb_prev closing for {r.code} {r.name}")


def load_close(folder: Path | str) -> CloseData:
    """A close folder holding gl.csv, tb_prev.csv, tb_curr.csv and vendors.csv."""
    folder = Path(folder)
    return load_files(folder / "tb_prev.csv", folder / "tb_curr.csv", folder / "gl.csv", folder / "vendors.csv")


def load_files(tb_prev_path: Path | str, tb_curr_path: Path | str, gl_path: Path | str,
               vendors_path: Path | str) -> CloseData:
    """The same checks as load_close, for files with any names (problems still name each file's role)."""
    problems: list[str] = []
    gl = _parse_gl(_read(Path(gl_path), GL_COLUMNS, problems), problems)
    tb_prev = _parse_tb(_read(Path(tb_prev_path), TB_COLUMNS, problems), "tb_prev.csv", problems)
    tb_curr = _parse_tb(_read(Path(tb_curr_path), TB_COLUMNS, problems), "tb_curr.csv", problems)
    vendors = _parse_vendors(_read(Path(vendors_path), VENDOR_COLUMNS, problems), problems)
    if problems:
        raise InputError(problems)
    periods = sorted({ln.period for ln in gl})
    data = CloseData(periods[0] if periods else "", periods[-1] if periods else "", tb_prev, tb_curr, gl, vendors)
    _reconcile(data, problems)
    if problems:
        raise InputError(problems)
    return data
