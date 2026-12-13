"""Flux screen: flag accounts whose movement breaches both thresholds.

P&L accounts compare month activity; balance-sheet accounts compare closing balances.
An account is flagged when |delta| >= abs_threshold AND (|delta| / |prev| >= pct_threshold,
or prev is zero). Sign convention throughout: debit positive, credit negative.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from core.tb import TBRow

PCT_THRESHOLD = 0.10
ABS_THRESHOLD = 50_000


@dataclass(frozen=True)
class Thresholds:
    pct: float = PCT_THRESHOLD
    abs: int = ABS_THRESHOLD

    def __post_init__(self) -> None:
        if not 0 <= self.pct < 10:
            raise ValueError(f"pct threshold must be a fraction such as 0.10, got {self.pct}")
        if self.abs < 0:
            raise ValueError(f"abs threshold must be >= 0, got {self.abs}")


@dataclass(frozen=True)
class FluxRow:
    code: str
    name: str
    statement: str
    prev: int
    curr: int
    flagged: bool

    @property
    def basis(self) -> str:
        return "period activity" if self.statement == "PL" else "closing balance"

    @property
    def delta(self) -> int:
        return self.curr - self.prev

    @property
    def pct(self) -> float | None:
        return None if self.prev == 0 else self.delta / abs(self.prev)

    @property
    def reason(self) -> str:
        """Why it was (or wasn't) flagged, in screen terms."""
        if not self.flagged:
            return "within thresholds"
        if self.prev == 0:
            return "new balance"
        if self.curr == 0:
            return "balance cleared"
        if (self.prev > 0) != (self.curr > 0):
            return "sign flip"
        return "increase" if abs(self.curr) > abs(self.prev) else "decrease"


def basis_amount(row: TBRow) -> int:
    return row.activity if row.statement == "PL" else row.closing


def is_breach(prev: int, curr: int, t: Thresholds) -> bool:
    delta = curr - prev
    return abs(delta) >= t.abs and (prev == 0 or abs(delta) >= t.pct * abs(prev))


def screen(prev_tb: Sequence[TBRow], curr_tb: Sequence[TBRow], pct_threshold: float = PCT_THRESHOLD,
           abs_threshold: int = ABS_THRESHOLD) -> tuple[FluxRow, ...]:
    t = Thresholds(pct_threshold, abs_threshold)
    prev = {r.code: r for r in prev_tb}
    missing = [c.code for c in curr_tb if c.code not in prev]
    if missing:
        raise ValueError(f"accounts missing from previous TB: {missing}")
    out = []
    for c in curr_tb:
        p, q = basis_amount(prev[c.code]), basis_amount(c)
        out.append(FluxRow(c.code, c.name, c.statement, p, q, is_breach(p, q, t)))
    return tuple(out)
