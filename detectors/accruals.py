"""Last month's accruals that were not reversed this month."""
from __future__ import annotations

from collections import Counter

from core.findings import Finding
from core.formatting import inr
from detectors.fixes import FixError, accrual_target, reverse_accrual
from detectors.index import Index

CONF_NO_REVERSAL = 0.80
CONF_WITH_BILL = 0.90


def detect_unreversed_accruals(ix: Index) -> list[Finding]:
    acc = ix.accrued_account
    if acc is None:
        return []
    journals = [j for j in ix.journals.values() if j.source == "JOURNAL"]
    reversals = Counter((ln.account_code, ln.credit) for j in journals if j.period == ix.curr and j.amount_on(acc) > 0
                        for ln in j.lines if ln.account_code != acc and ln.credit)
    findings = []
    for j in sorted((x for x in journals if x.period == ix.prev), key=lambda x: x.je_id):
        try:
            target = accrual_target(ix, j)
        except FixError:
            continue
        if reversals[target] > 0:
            reversals[target] -= 1
            continue
        account, amount = target
        billed = [b for b in ix.bills(ix.curr) if b.primary.account_code == account]
        findings.append(Finding(
            type="accrual_not_reversed", je_ids=(j.je_id,), accounts=(account, acc), amount=amount,
            confidence=CONF_WITH_BILL if billed else CONF_NO_REVERSAL, detector="accruals",
            related_je_ids=tuple(b.je_id for b in billed[:3]),
            proposed_entry=reverse_accrual(ix, j),
            evidence=f"{ix.prev} accrual {j.je_id} ({inr(amount)} to {account}) has no reversal in {ix.curr}"
                     + (f"; the actual bill {billed[0].doc_no} was also expensed" if billed else "")))
    return findings
