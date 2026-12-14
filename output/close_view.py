"""Everything the workbook and the reviewer UI show, computed once by code from the inputs and a report."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

from baselines.rules import assess
from core.bridge import Bridge, build_bridge
from core.findings import AccountAssessment, CloseReport, Finding, net_of
from core.flux import FluxRow, Thresholds, screen
from core.loader import CloseData
from core.tb import TBRow
from corrections.proforma import Movement, before_after, proforma_tb
from corrections.validate import EntryCheck, check_report
from detectors.index import build_index
from review.decisions import Decision, Decisions, is_posted, status_of


@dataclass(frozen=True)
class ProposedEntry:
    ref: str  # ADJ-001, in report order
    finding: Finding
    check: EntryCheck
    decision: Decision

    @property
    def posted(self) -> bool:
        return is_posted(self.check, self.decision)


@dataclass(frozen=True)
class CloseView:
    data: CloseData
    report: CloseReport
    t: Thresholds
    flux: tuple[FluxRow, ...]
    bridges: tuple[Bridge, ...]  # flagged accounts only
    entries: tuple[ProposedEntry, ...]
    movements: Mapping[str, Movement]  # account code -> before/after the posted entries
    proforma: tuple[TBRow, ...]

    @property
    def labels(self) -> dict[str, AccountAssessment]:
        return {a.account: a for a in self.report.assessments}

    @property
    def posted(self) -> tuple[Finding, ...]:
        return tuple(e.finding for e in self.entries if e.posted)

    @property
    def names(self) -> dict[str, str]:
        return {r.code: r.name for r in self.data.tb_curr}

    @property
    def adjustments(self) -> dict[str, int]:
        """Net posted adjustment per account (debit positive)."""
        return net_of(ln for f in self.posted for ln in f.proposed_entry)

    @property
    def profit_impact(self) -> int:
        """How much the posted entries raise (+) or lower (-) profit: P&L debits lower it."""
        pl = {r.code for r in self.data.tb_curr if r.statement == "PL"}
        return -sum(v for a, v in self.adjustments.items() if a in pl)


NOT_INVESTIGATED = "not investigated in this run; rules label"


def complete(report: CloseReport, flux: tuple[FluxRow, ...], t: Thresholds) -> CloseReport:
    """A report from a partial run (say, --accounts 6100) gets the rules label for every flagged account it
    skipped, marked with a note, so every flagged account has exactly one label downstream."""
    have = {a.account for a in report.assessments}
    missing = [r for r in flux if r.flagged and r.code not in have]
    if not missing:
        return report
    filled = tuple(replace(assess(r, list(report.findings), t), note=NOT_INVESTIGATED) for r in missing)
    note = f"{len(missing)} flagged accounts were not investigated in this run and carry the rules label"
    return replace(report, assessments=report.assessments + filled, notes=report.notes + (note,))


def build_view(data: CloseData, report: CloseReport, decisions: Decisions | None = None,
               t: Thresholds = Thresholds()) -> CloseView:
    decisions = decisions or {}
    flux = screen(data.tb_prev, data.tb_curr, t.pct, t.abs)
    report = complete(report, flux, t)
    checks = check_report(build_index(data), report)
    entries = tuple(ProposedEntry(f"ADJ-{i:03d}", f, c, status_of(f, decisions))
                    for i, (f, c) in enumerate(zip(report.findings, checks), 1))
    posted = [e.finding for e in entries if e.posted]
    bridges = tuple(build_bridge(data, r) for r in flux if r.flagged)
    movements = {m.code: m for m in before_after(data, posted, t)}
    return CloseView(data, report, t, flux, bridges, entries, movements, proforma_tb(data.tb_curr, posted))
