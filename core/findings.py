"""Output model shared by every investigator (rules baseline now, LLM agent later).

The scoring harness only reads these types, so any method that produces a CloseReport
can be scored the same way.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

ERROR_TYPES = ("duplicate", "wrong_period", "misclassification", "accrual_not_reversed", "transposition")
ACCOUNT_LABELS = ("booking_error", "business_change", "mixed", "knock_on", "normal_volatility")
ERRORISH_LABELS = frozenset({"booking_error", "mixed"})


@dataclass(frozen=True)
class EntryLine:
    account: str
    debit: int = 0
    credit: int = 0

    @property
    def net(self) -> int:
        return self.debit - self.credit


def entry_from_net(nets: dict[str, int]) -> tuple[EntryLine, ...]:
    """Debits first, then credits, zero lines dropped."""
    debits = [EntryLine(a, debit=v) for a, v in sorted(nets.items()) if v > 0]
    credits = [EntryLine(a, credit=-v) for a, v in sorted(nets.items()) if v < 0]
    return tuple(debits + credits)


def net_of(lines: Iterable[EntryLine]) -> dict[str, int]:
    out: dict[str, int] = {}
    for ln in lines:
        out[ln.account] = out.get(ln.account, 0) + ln.net
    return {a: v for a, v in out.items() if v}


@dataclass(frozen=True)
class Finding:
    type: str  # one of ERROR_TYPES
    je_ids: tuple[str, ...]  # the journal(s) believed to be wrong
    accounts: tuple[str, ...]  # non-control accounts misstated
    amount: int
    confidence: float
    evidence: str
    proposed_entry: tuple[EntryLine, ...]
    detector: str
    related_je_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.type not in ERROR_TYPES:
            raise ValueError(f"unknown error type {self.type!r}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")
        if sum(ln.net for ln in self.proposed_entry) != 0:
            raise ValueError(f"proposed entry for {self.je_ids} does not balance")

    def impact_on(self, account: str) -> int:
        """How much this error misstates the account (debit positive) = minus the correction."""
        return -sum(ln.net for ln in self.proposed_entry if ln.account == account)


@dataclass(frozen=True)
class AccountAssessment:
    account: str
    label: str  # one of ACCOUNT_LABELS
    delta: int
    explained_by_errors: int
    finding_je_ids: tuple[str, ...] = ()
    note: str = ""

    def __post_init__(self) -> None:
        if self.label not in ACCOUNT_LABELS:
            raise ValueError(f"unknown account label {self.label!r}")


@dataclass(frozen=True)
class CloseReport:
    method: str
    findings: tuple[Finding, ...]
    assessments: tuple[AccountAssessment, ...]
    usage: tuple[tuple[str, int], ...] = ()  # e.g. (("input_tokens", 1200), ...)
    notes: tuple[str, ...] = ()
