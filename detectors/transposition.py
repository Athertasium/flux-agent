"""Keying errors: a bill whose amount matches nothing in the vendor's history, but one
adjacent-digit swap of it equals the vendor's usual amount (e.g. 57,000 keyed for 75,000).

Only vendors that bill a fixed amount qualify (the same amount at least MIN_REPEATS times):
for vendors whose bills vary, a swap matching some past bill is usually coincidence.
"""
from __future__ import annotations

from collections import Counter

from core.findings import Finding
from core.formatting import inr
from detectors.fixes import rekey_amount
from detectors.index import Index

MIN_REPEATS = 2
CONF = 0.60


def adjacent_swaps(n: int) -> list[int]:
    s = str(n)
    swaps = (s[:i] + s[i + 1] + s[i] + s[i + 2:] for i in range(len(s) - 1) if s[i] != s[i + 1])
    return [int(t) for t in swaps if t[0] != "0"]


def detect_transpositions(ix: Index, skip: set[str] | None = None) -> list[Finding]:
    skip = skip or set()
    history: dict[str, list[tuple[str, int]]] = {}
    for j in ix.bills():
        history.setdefault(j.counterparty, []).append((j.je_id, j.primary.debit))
    findings = []
    for j in ix.bills(ix.curr):
        vendor = ix.vendors_by_name.get(j.counterparty)
        if vendor is None or j.je_id in skip:
            continue
        amount = j.primary.debit
        others = [(je, a) for je, a in history[j.counterparty] if je != j.je_id]
        usual = Counter(a for _, a in others)
        if usual[amount]:
            continue
        hits = [t for t in adjacent_swaps(amount) if usual[t] >= MIN_REPEATS]
        if not hits:
            continue
        true_net = hits[0]
        ref = next(je for je, a in others if a == true_net)
        findings.append(Finding(
            type="transposition", je_ids=(j.je_id,), accounts=(j.primary.account_code,), amount=abs(true_net - amount),
            confidence=CONF, detector="transposition", related_je_ids=(ref,),
            proposed_entry=rekey_amount(ix, j, true_net),
            evidence=f"{j.counterparty} {j.doc_no} keyed at {inr(amount)}; vendor usually bills {inr(true_net)} "
                     f"({usual[true_net]} past bills, e.g. {ref}), which is the same digits swapped"))
    return findings
