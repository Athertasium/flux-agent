"""Trial balance row and posting. Sign convention: debit positive, credit negative."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Protocol, Sequence


class PostingLine(Protocol):
    account: str
    debit: int
    credit: int


@dataclass(frozen=True)
class TBRow:
    code: str
    name: str
    type: str
    statement: str  # BS | PL
    opening: int  # balance before the period (PL: year-to-date)
    period_debit: int
    period_credit: int

    @property
    def activity(self) -> int:
        return self.period_debit - self.period_credit

    @property
    def closing(self) -> int:
        return self.opening + self.activity

    def as_dict(self) -> dict[str, object]:
        return {"account_code": self.code, "account_name": self.name, "type": self.type,
                "statement": self.statement, "opening_balance": self.opening, "period_debit": self.period_debit,
                "period_credit": self.period_credit, "closing_balance": self.closing}


def apply_entry(tb: Sequence[TBRow], lines: Iterable[PostingLine]) -> tuple[TBRow, ...]:
    """Return a new TB with the entry posted into the period."""
    rows = {r.code: r for r in tb}
    for ln in lines:
        if ln.account not in rows:
            raise KeyError(f"account {ln.account} is not in the trial balance")
        r = rows[ln.account]
        rows[ln.account] = replace(r, period_debit=r.period_debit + ln.debit, period_credit=r.period_credit + ln.credit)
    return tuple(rows[r.code] for r in tb)
