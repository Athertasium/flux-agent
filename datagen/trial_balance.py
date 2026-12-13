"""Build a trial balance from generator journal entries (generator side only)."""
from __future__ import annotations

from datetime import date
from typing import Sequence

from core.tb import TBRow
from datagen.coa import ACCOUNTS
from datagen.ledger import JE, month_end


def build_tb(ledger: Sequence[JE], y: int, m: int) -> tuple[TBRow, ...]:
    start, end = date(y, m, 1), month_end(y, m)
    opening: dict[str, int] = {}
    debit: dict[str, int] = {}
    credit: dict[str, int] = {}
    for je in ledger:
        if je.posting_date > end:
            continue
        for ln in je.lines:
            if je.posting_date < start:
                opening[ln.account] = opening.get(ln.account, 0) + ln.net
            else:
                debit[ln.account] = debit.get(ln.account, 0) + ln.debit
                credit[ln.account] = credit.get(ln.account, 0) + ln.credit
    return tuple(TBRow(a.code, a.name, a.type, a.statement, opening.get(a.code, 0), debit.get(a.code, 0),
                       credit.get(a.code, 0)) for a in ACCOUNTS)
