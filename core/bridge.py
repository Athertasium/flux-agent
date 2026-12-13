"""Variance bridge: split an account's movement into drivers that add back exactly to the total.

P&L accounts: delta = curr month activity - prev month activity, split by counterparty, so each
driver is (curr - prev) for that counterparty.
Balance-sheet accounts: delta = closing change = curr month activity, split by counterparty of the
curr-month movements; prev-month movement is shown for context only.

Lines with no counterparty are grouped by source (e.g. "(journal)"), and employee expense
claims are pooled, so manual journals such as accruals and reversals form their own driver.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

from core.flux import FluxRow
from core.loader import CloseData, GLLine

DEFAULT_TOP = 8
MAX_JE_IDS = 12


@dataclass(frozen=True)
class Driver:
    key: str
    prev: int  # prev-month activity for this key
    curr: int  # curr-month activity for this key
    delta: int  # this driver's contribution to the account delta
    prev_docs: int  # distinct journals in prev month
    curr_docs: int
    kind: str  # new | absent | changed | unchanged | movement | other
    curr_je_ids: tuple[str, ...] = ()
    prev_je_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Bridge:
    code: str
    name: str
    statement: str
    prev: int
    curr: int
    drivers: tuple[Driver, ...]

    @property
    def delta(self) -> int:
        return self.curr - self.prev

    @property
    def residual(self) -> int:
        """Delta not covered by drivers. Always zero; asserted in tests."""
        return self.delta - sum(d.delta for d in self.drivers)


def driver_key(ln: GLLine) -> str:
    if ln.source == "EXP":
        return "(employee expense claims)"
    return ln.counterparty or f"({ln.source.lower()})"


def _group(lines: Sequence[GLLine]) -> dict[str, tuple[int, tuple[str, ...]]]:
    totals: dict[str, int] = defaultdict(int)
    jes: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for ln in lines:
        k = driver_key(ln)
        totals[k] += ln.net
        jes[k][ln.je_id] += ln.net
    # largest journals first, so the cap keeps the ones that matter
    return {k: (totals[k], tuple(sorted(jes[k], key=lambda j: -abs(jes[k][j])))) for k in totals}


def _kind(statement: str, prev: int, curr: int, prev_docs: int, curr_docs: int) -> str:
    """'new'/'absent' mean no postings at all, not postings that happen to net to zero."""
    if statement == "BS":
        return "movement"
    if prev_docs == 0:
        return "new"
    if curr_docs == 0:
        return "absent"
    return "unchanged" if prev == curr else "changed"


def _roll_up(drivers: list[Driver], top: int) -> tuple[Driver, ...]:
    ranked = sorted(drivers, key=lambda d: (-abs(d.delta), d.key))
    if len(ranked) <= top:
        return tuple(ranked)
    head, tail = ranked[:top], ranked[top:]
    other = Driver(key=f"(other - {len(tail)} counterparties)", prev=sum(d.prev for d in tail),
                   curr=sum(d.curr for d in tail), delta=sum(d.delta for d in tail),
                   prev_docs=sum(d.prev_docs for d in tail), curr_docs=sum(d.curr_docs for d in tail), kind="other")
    return tuple(head) + (other,)


def build_bridge(data: CloseData, row: FluxRow, top: int = DEFAULT_TOP) -> Bridge:
    prev = _group(data.lines(row.code, data.prev_period))
    curr = _group(data.lines(row.code, data.curr_period))
    drivers = []
    for k in set(prev) | set(curr):
        p, p_ids = prev.get(k, (0, ()))
        c, c_ids = curr.get(k, (0, ()))
        delta = c if row.statement == "BS" else c - p
        if delta == 0 and row.statement == "BS" and c == 0:
            continue  # moved last month only: no part of this month's change
        drivers.append(Driver(k, p, c, delta, len(p_ids), len(c_ids),
                              _kind(row.statement, p, c, len(p_ids), len(c_ids)),
                              c_ids[:MAX_JE_IDS], p_ids[:MAX_JE_IDS]))
    return Bridge(row.code, row.name, row.statement, row.prev, row.curr, _roll_up(drivers, top))
