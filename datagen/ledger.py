"""Journal entry model, calendar helpers and the generation context."""
from __future__ import annotations

import calendar
import itertools
import random
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Iterable

FY_START = date(2026, 4, 1)
GL_START = date(2026, 10, 1)
END = date(2026, 11, 30)
PREV = (2026, 10)
CURR = (2026, 11)
MONTHS: tuple[tuple[int, int], ...] = tuple((2026, m) for m in range(4, 12))


@dataclass(frozen=True)
class Line:
    account: str
    debit: int = 0
    credit: int = 0

    @property
    def net(self) -> int:
        return self.debit - self.credit


@dataclass(frozen=True)
class JE:
    posting_date: date
    source: str  # OPENING | AP | AR | BANK | PAYROLL | EXP | JOURNAL
    lines: tuple[Line, ...]
    counterparty: str = ""
    doc_no: str = ""
    doc_date: date | None = None
    narration: str = ""
    tags: tuple[str, ...] = ()  # ground truth only; never exported
    key: str = ""  # internal stable key for targeting; never exported

    @property
    def is_balanced(self) -> bool:
        return sum(ln.net for ln in self.lines) == 0

    def amount_on(self, account: str) -> int:
        return sum(ln.net for ln in self.lines if ln.account == account)


def dr(account: str, amount: int) -> Line:
    return Line(account, debit=amount)


def cr(account: str, amount: int) -> Line:
    return Line(account, credit=amount)


def net_by_account(lines: Iterable[Line]) -> dict[str, int]:
    totals: dict[str, int] = defaultdict(int)
    for ln in lines:
        totals[ln.account] += ln.net
    return dict(totals)


def lines_from_net(nets: dict[str, int]) -> tuple[Line, ...]:
    """Debits first, then credits; zero nets dropped."""
    debits = [dr(a, v) for a, v in sorted(nets.items()) if v > 0]
    credits = [cr(a, -v) for a, v in sorted(nets.items()) if v < 0]
    return tuple(debits + credits)


def correcting_lines(wrong: Iterable[Line], right: Iterable[Line]) -> tuple[Line, ...]:
    """The entry that turns `wrong` into `right` (right - wrong, per account)."""
    w, r = net_by_account(wrong), net_by_account(right)
    return lines_from_net({a: r.get(a, 0) - w.get(a, 0) for a in set(w) | set(r)})


# --- calendar ---------------------------------------------------------------
def month_end(y: int, m: int) -> date:
    return date(y, m, calendar.monthrange(y, m)[1])


def next_month(y: int, m: int) -> tuple[int, int]:
    return (y + 1, 1) if m == 12 else (y, m + 1)


def month_label(y: int, m: int) -> str:
    return date(y, m, 1).strftime("%b-%Y")


def working_day(y: int, m: int, day: int) -> date:
    """Clamp to the month and move Sundays to Monday (or Saturday at month end)."""
    d = date(y, m, min(max(day, 1), calendar.monthrange(y, m)[1]))
    if d.weekday() == 6:
        d = d + timedelta(days=1) if d.day < calendar.monthrange(y, m)[1] else d - timedelta(days=1)
    return d


def in_window(d: date) -> bool:
    return d <= END


# --- generation context -----------------------------------------------------
@dataclass
class Ctx:
    """Per-run state: RNG, narration style and document number sequences."""

    rng: random.Random
    style: str  # full | short | minimal
    _seq: dict[str, itertools.count] = field(default_factory=dict)

    def doc(self, prefix: str, width: int = 4) -> str:
        counter = self._seq.setdefault(prefix, itertools.count(1))
        return f"{prefix}/26-27/{next(counter):0{width}d}"

    def narr(self, full: str, short: str, minimal: str) -> str:
        if self.style == "full":
            return full
        if self.style == "short":
            return short
        return minimal if self.rng.random() < 0.7 else short

    def jitter(self, base: int, pct: float) -> int:
        return int(round(base * (1 + self.rng.uniform(-pct, pct)), -1)) if pct else base

    def rand_day(self, y: int, m: int, lo: int = 1, hi: int = 31) -> date:
        return working_day(y, m, self.rng.randint(lo, min(hi, calendar.monthrange(y, m)[1])))
