"""Duplicate vendor bills: same vendor and same invoice number (after normalising), or same
vendor and same amount a few days apart."""
from __future__ import annotations

import re
from collections import defaultdict

from core.findings import Finding
from core.formatting import inr
from detectors.fixes import reverse_journal
from detectors.index import Index, Journal

SAME_AMOUNT_WINDOW_DAYS = 10
SAME_AMOUNT_MIN = 10_000  # small repeat bills (cabs, couriers) collide on amount by chance
CONF_SAME_DOC = 0.95
CONF_SAME_AMOUNT = 0.55


def normalise_doc(doc: str) -> str:
    """'BRM/26-27/0015', 'brm-26-27-0015' and 'BRM/0015' all become 'brm15'."""
    s = re.sub(r"[^a-z0-9]", "", doc.lower().replace("26-27", ""))
    m = re.fullmatch(r"([a-z]+)0*(\d+)", s)
    return f"{m.group(1)}{m.group(2)}" if m else s


def _finding(ix: Index, dup: Journal, orig: Journal, conf: float, why: str) -> Finding:
    p = dup.primary
    return Finding(type="duplicate", je_ids=(dup.je_id,), accounts=(p.account_code,), amount=p.debit,
                   confidence=conf, detector="duplicates", related_je_ids=(orig.je_id,), proposed_entry=reverse_journal(dup),
                   evidence=f"{dup.counterparty}: {dup.doc_no} on {dup.posting_date} {why} {orig.doc_no} on "
                            f"{orig.posting_date} ({orig.je_id}), {inr(p.debit)} each; reverse the later posting")


def detect_duplicates(ix: Index) -> list[Finding]:
    bills = ix.bills()
    findings: dict[str, Finding] = {}
    by_doc: dict[tuple[str, str], list[Journal]] = defaultdict(list)
    for j in bills:
        by_doc[(j.counterparty, normalise_doc(j.doc_no))].append(j)
    for group in by_doc.values():
        for later in group[1:]:
            if later.period == ix.curr:
                findings[later.je_id] = _finding(ix, later, group[0], CONF_SAME_DOC, "repeats invoice number of")
    by_amount: dict[tuple[str, int], list[Journal]] = defaultdict(list)
    for j in (b for b in bills if b.primary.debit >= SAME_AMOUNT_MIN):
        by_amount[(j.counterparty, j.primary.debit)].append(j)
    for group in by_amount.values():
        for earlier, later in zip(group, group[1:]):
            close = (later.posting_date - earlier.posting_date).days <= SAME_AMOUNT_WINDOW_DAYS
            if close and later.period == ix.curr and later.je_id not in findings:
                findings[later.je_id] = _finding(ix, later, earlier, CONF_SAME_AMOUNT, "has the same amount as")
    return list(findings.values())
