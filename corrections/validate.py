"""Code checks every proposed correcting entry before it is posted (milestone 5).

An entry is valid when it balances, uses only accounts in the trial balance, cites a journal that exists,
carries an amount taken from that journal (or, for a transposition, re-keys it to a different positive
amount), does not contradict an account labelled as a real change, and corrects a journal no earlier
entry already corrected.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from core.findings import CloseReport, Finding
from detectors.index import Index, Journal

NO_FIX_LABELS = frozenset({"business_change", "normal_volatility"})


@dataclass(frozen=True)
class EntryCheck:
    je_ids: tuple[str, ...]
    problems: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.problems


def _amount_problem(f: Finding, j: Journal) -> str | None:
    if f.type == "transposition":
        p = j.primary
        true_net = p.debit + sum(ln.net for ln in f.proposed_entry if ln.account == p.account_code)
        if true_net <= 0 or true_net == p.debit:
            return f"transposition must re-key {j.je_id} to a different positive amount"
        return None
    if f.amount not in {ln.debit or ln.credit for ln in j.lines}:
        return f"amount {f.amount} is not on journal {j.je_id}"
    return None


def check_entry(ix: Index, f: Finding, labels: Mapping[str, str] | None = None) -> EntryCheck:
    problems = []
    if not f.proposed_entry or sum(ln.net for ln in f.proposed_entry) != 0:
        problems.append("entry is empty or does not balance")
    problems += [f"account {ln.account} is not in the trial balance"
                 for ln in f.proposed_entry if ln.account not in ix.account_types]
    for je in f.je_ids:
        j = ix.journals.get(je)
        problem = _amount_problem(f, j) if j else f"journal {je} does not exist"
        if problem:
            problems.append(problem)
    problems += [f"account {a} is labelled {labels[a]}; a correction there contradicts the label"
                 for a in f.accounts if (labels or {}).get(a) in NO_FIX_LABELS]
    return EntryCheck(f.je_ids, tuple(problems))


def check_report(ix: Index, report: CloseReport) -> tuple[EntryCheck, ...]:
    """One check per finding, in report order; a journal may be corrected only once."""
    labels = {a.account: a.label for a in report.assessments}
    seen: set[str] = set()
    checks = []
    for f in report.findings:
        c = check_entry(ix, f, labels)
        repeated = tuple(f"journal {je} is already corrected by an earlier entry" for je in f.je_ids if je in seen)
        checks.append(EntryCheck(c.je_ids, c.problems + repeated))
        seen.update(f.je_ids)
    return tuple(checks)


def valid_findings(ix: Index, report: CloseReport) -> tuple[Finding, ...]:
    return tuple(f for f, c in zip(report.findings, check_report(ix, report)) if c.ok)
