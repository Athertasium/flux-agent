"""Rules-only baseline: detectors + fixed labelling logic, no LLM.

Flux-scoped (default): only findings that touch a flagged account are reported, because the
product investigates what the flux screen surfaces. Full-scan mode keeps every finding.

Account labels:
  - findings touch the account: if the movement left after removing the errors would no
    longer breach the thresholds -> booking_error, else mixed
  - no findings: P&L -> business_change, balance sheet -> knock_on
  (rules cannot tell knock-on from a real BS change, or noise from a business change)
"""
from __future__ import annotations

from core.findings import AccountAssessment, CloseReport, Finding
from core.flux import FluxRow, Thresholds, is_breach, screen
from core.loader import CloseData
from detectors import run_all
from detectors.index import build_index

METHOD = "rules"


def error_label(row: FluxRow, explained: int, t: Thresholds) -> str:
    """An account with errors: booking_error if the movement left after removing them no longer breaches."""
    return "mixed" if is_breach(row.prev, row.delta - explained + row.prev, t) else "booking_error"


def default_label(row: FluxRow) -> str:
    """An account without errors, when nothing better is known."""
    return "business_change" if row.statement == "PL" else "knock_on"


def assess(row: FluxRow, findings: list[Finding], t: Thresholds) -> AccountAssessment:
    relevant = [f for f in findings if row.code in f.accounts]
    explained = sum(f.impact_on(row.code) for f in relevant)
    label = error_label(row, explained, t) if relevant else default_label(row)
    return AccountAssessment(account=row.code, label=label, delta=row.delta, explained_by_errors=explained,
                             finding_je_ids=tuple(j for f in relevant for j in f.je_ids))


def investigate(data: CloseData, t: Thresholds = Thresholds(), scoped: bool = True) -> CloseReport:
    flagged = [r for r in screen(data.tb_prev, data.tb_curr, t.pct, t.abs) if r.flagged]
    flagged_codes = {r.code for r in flagged}
    findings = run_all(build_index(data))
    if scoped:
        findings = [f for f in findings if flagged_codes & set(f.accounts)]
    return CloseReport(method=METHOD if scoped else f"{METHOD}-fullscan", findings=tuple(findings),
                       assessments=tuple(assess(r, findings, t) for r in flagged))
