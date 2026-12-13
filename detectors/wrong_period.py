"""Bills for a later month booked in the current one.

Two signals:
  1. the narration names a future month ("Rent for Dec-2026", "Dec-26"), or
  2. a vendor that billed once last month bills twice this month, for the same amount.
"""
from __future__ import annotations

import re
from collections import defaultdict

from core.findings import Finding
from core.formatting import inr
from detectors.fixes import FixError, move_to_prepaid
from detectors.index import Index, Journal

_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MONTH_RE = re.compile(r"\b(" + "|".join(_MONTHS) + r")[a-z]*[\s\-'/]*(?:20)?(\d{2})\b", re.IGNORECASE)
SAME_AMOUNT_TOLERANCE = 0.02
CONF_NARRATION = 0.90
CONF_PATTERN = 0.70


def service_month(narration: str) -> str | None:
    """'Office rent for Dec-2026' -> '2026-12'."""
    m = _MONTH_RE.search(narration)
    if not m:
        return None
    return f"20{m.group(2)}-{_MONTHS.index(m.group(1)[:3].lower()) + 1:02d}"


def _finding(ix: Index, j: Journal, conf: float, why: str, related: tuple[str, ...] = ()) -> Finding | None:
    p = j.primary
    try:
        entry = move_to_prepaid(ix, j)
    except FixError:
        return None
    return Finding(type="wrong_period", je_ids=(j.je_id,), accounts=(p.account_code, ix.prepaid_account or ""),
                   amount=p.debit, confidence=conf, detector="wrong_period", related_je_ids=related,
                   proposed_entry=entry,
                   evidence=f"{j.counterparty} {j.doc_no} ({inr(p.debit)}, posted {j.posting_date}): {why}; "
                            f"move to prepaid and expense next month")


def detect_wrong_period(ix: Index) -> list[Finding]:
    findings: dict[str, Finding] = {}
    for j in ix.bills(ix.curr):
        month = service_month(j.narration)
        if month and month > ix.curr:
            f = _finding(ix, j, CONF_NARRATION, f"narration says the service is for {month}")
            if f:
                findings[j.je_id] = f
    counts: dict[str, dict[str, list[Journal]]] = defaultdict(lambda: defaultdict(list))
    for j in ix.bills():
        counts[j.counterparty][j.period].append(j)
    for vendor, by_period in counts.items():
        prev, curr = by_period.get(ix.prev, []), by_period.get(ix.curr, [])
        if len(prev) != 1 or len(curr) != 2:
            continue
        first, second = curr
        a, b = first.primary.debit, second.primary.debit
        if abs(a - b) <= SAME_AMOUNT_TOLERANCE * max(a, b) and second.je_id not in findings:
            f = _finding(ix, second, CONF_PATTERN, f"monthly vendor billed twice this month (also {first.doc_no})",
                         (first.je_id,))
            if f:
                findings[second.je_id] = f
    return list(findings.values())
