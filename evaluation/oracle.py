"""A perfect investigation built from the answer key, so later stages (the memo) can be scored on their own.

Only evaluation/ may read the answer key, so this lives here. It reports every in-scope error with the
key's correcting entry, labels each flagged account as the key expects, and writes the investigator's note
from the key's descriptions (the memo stage drops any of their numbers that do not ground).
"""
from __future__ import annotations

from typing import Any

from core.findings import AccountAssessment, CloseReport, EntryLine, Finding

METHOD = "oracle"


def _finding(e: dict[str, Any]) -> Finding:
    entry = tuple(EntryLine(r["account_code"], r["debit"], r["credit"]) for r in e["correct_entry"])
    return Finding(e["type"], tuple(e["je_ids"]), tuple(e["accounts"]), e["amount"], 1.0, e["description"], entry,
                   METHOD, tuple(e.get("related_je_ids", ())))


def _note(code: str, key: dict[str, Any]) -> str:
    causes = [e["description"] for e in key["errors"] if e["in_flux_scope"] and code in e["accounts"]]
    causes += [b["description"] for b in key["business_changes"] if code in b["accounts"]]
    return ". ".join(c.rstrip(".") for c in causes) + ("." if causes else "")


def oracle_report(key: dict[str, Any]) -> CloseReport:
    findings = tuple(_finding(e) for e in key["errors"] if e["in_flux_scope"])
    assessments = []
    for f in key["flux_flags"]:
        code = f["account_code"]
        relevant = [x for x in findings if code in x.accounts]
        assessments.append(AccountAssessment(code, f["expected_label"], f["delta"],
                                             sum(x.impact_on(code) for x in relevant),
                                             tuple(j for x in relevant for j in x.je_ids), note=_note(code, key)))
    return CloseReport(METHOD, findings, tuple(assessments))
