"""Journal-level view of the GL plus the lookups detectors need.

Detectors only see the agent's inputs (GL, TBs, vendor master). Special accounts are found
by name in the trial balance, never by hard-coded generator constants.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date

from core.loader import CloseData, GLLine, VendorRow


@dataclass(frozen=True)
class Journal:
    je_id: str
    posting_date: date
    period: str
    source: str
    counterparty: str
    doc_no: str
    doc_date: date | None
    narration: str
    lines: tuple[GLLine, ...]

    def amount_on(self, account: str) -> int:
        return sum(ln.net for ln in self.lines if ln.account_code == account)

    @property
    def primary(self) -> GLLine:
        """The main debit line of a vendor bill: the largest debit (net amount beats GST)."""
        return max((ln for ln in self.lines if ln.debit), key=lambda ln: ln.debit)


@dataclass(frozen=True)
class Index:
    data: CloseData
    journals: dict[str, Journal]
    vendors_by_name: dict[str, VendorRow]
    account_types: dict[str, str]
    accrued_account: str | None
    prepaid_account: str | None

    @property
    def prev(self) -> str:
        return self.data.prev_period

    @property
    def curr(self) -> str:
        return self.data.curr_period

    def bills(self, period: str | None = None) -> list[Journal]:
        """Vendor bills (AP source with a counterparty), oldest first."""
        out = [j for j in self.journals.values() if j.source == "AP" and j.counterparty
               and (period is None or j.period == period)]
        return sorted(out, key=lambda j: (j.posting_date, j.je_id))

    def is_expense(self, account: str) -> bool:
        return self.account_types.get(account) == "expense"


def _find_account(data: CloseData, *keywords: str) -> str | None:
    for row in data.tb_curr:
        name = row.name.lower()
        if all(k in name for k in keywords):
            return row.code
    return None


def build_index(data: CloseData) -> Index:
    grouped: dict[str, list[GLLine]] = defaultdict(list)
    for ln in data.gl:
        grouped[ln.je_id].append(ln)
    journals = {}
    for je_id, lines in grouped.items():
        h = lines[0]
        journals[je_id] = Journal(je_id, h.posting_date, h.period, h.source, h.counterparty, h.doc_no, h.doc_date,
                                  h.narration, tuple(lines))
    return Index(data=data, journals=journals, vendors_by_name={v.name: v for v in data.vendors},
                 account_types={r.code: r.type for r in data.tb_curr},
                 accrued_account=_find_account(data, "accrued"),
                 prepaid_account=_find_account(data, "prepaid", "expense"))
