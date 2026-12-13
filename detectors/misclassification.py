"""Bills posted to an account other than the vendor's default GL account."""
from __future__ import annotations

import re

from core.findings import Finding
from core.formatting import inr
from detectors.fixes import reclass
from detectors.index import Index

CONF_VENDOR_DEFAULT = 0.85
CONF_WITH_KEYWORD = 0.95
CAPEX_WORDS = re.compile(r"laptop|computer|server|printer|furniture|machine|equipment|asset", re.IGNORECASE)


def detect_misclassification(ix: Index) -> list[Finding]:
    findings = []
    for j in ix.bills(ix.curr):
        vendor = ix.vendors_by_name.get(j.counterparty)
        p = j.primary
        if vendor is None or p.account_code == vendor.default_account:
            continue
        posted, default = p.account_code, vendor.default_account
        capex_hint = ix.account_types.get(default) == "asset" and bool(CAPEX_WORDS.search(j.narration))
        findings.append(Finding(
            type="misclassification", je_ids=(j.je_id,), accounts=(default, posted), amount=p.debit,
            confidence=CONF_WITH_KEYWORD if capex_hint else CONF_VENDOR_DEFAULT, detector="misclassification",
            proposed_entry=reclass(ix, j, default),
            evidence=f"{j.counterparty} {j.doc_no} ({inr(p.debit)}) posted to {posted}; vendor's default account "
                     f"is {default}" + ("; narration describes a capital item" if capex_hint else "")))
    return findings
