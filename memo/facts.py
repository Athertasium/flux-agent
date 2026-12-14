"""Everything code computes for the memo: the numbers the model may use, and the fact sheet it sees.

The model never computes: every figure it may cite is in the fact sheet, pre-formatted the way the memo
writes money (₹4,20,000 and ₹4.20L), and the grounding check accepts only these numbers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.bridge import build_bridge
from core.findings import CloseReport, Finding
from core.flux import FluxRow, Thresholds, screen
from core.formatting import inr, inr_short
from core.loader import CloseData
from corrections.proforma import Movement, before_after
from corrections.validate import valid_findings
from detectors.index import build_index
from memo.grounding import Facts, strip_ungrounded

TOP_DRIVERS = 3
REVIEW_LABELS = ("mixed", "normal_volatility")
WHY = {"duplicate": "the same bill was posted twice; the fix reverses the second posting",
       "wrong_period": "the bill belongs to a later month",
       "misclassification": "the bill was posted to the wrong account",
       "accrual_not_reversed": "last month's accrual was never reversed, so the expense is counted twice",
       "transposition": "the amount was keyed with its digits swapped"}


@dataclass(frozen=True)
class AccountFacts:
    row: FluxRow
    label: str
    explained: int  # movement caused by the booking errors found
    after: Movement  # the same account after the corrections
    drivers: tuple[tuple[str, int], ...]  # (counterparty or source, contribution to the delta)
    note: str


@dataclass(frozen=True)
class MemoInputs:
    prev_period: str
    curr_period: str
    t: Thresholds
    accounts: tuple[AccountFacts, ...]
    findings: tuple[Finding, ...]  # valid corrections only
    movements: tuple[Movement, ...]
    profit_impact: int  # how much the corrections raise (+) or lower (-) profit
    names: dict[str, str]  # account code -> name, for every account in the trial balance

    @property
    def review(self) -> tuple[AccountFacts, ...]:
        return tuple(a for a in self.accounts if a.label in REVIEW_LABELS)

    @property
    def residual(self) -> tuple[AccountFacts, ...]:
        """Error-driven accounts that still breach after the corrections: the movement left is unexplained."""
        return tuple(a for a in self.accounts if a.label in ("booking_error", "mixed") and a.after.flagged_after)

    @property
    def counts(self) -> dict[str, int]:
        m = self.movements
        return {"flagged_accounts": len(self.accounts), "corrections": len(self.findings),
                "flagged_after_corrections": sum(x.flagged_after for x in m),
                "cleared_by_corrections": sum(x.flagged_before and not x.flagged_after for x in m),
                "newly_flagged_by_corrections": sum(x.flagged_after and not x.flagged_before for x in m),
                "items_needing_review": len(self.review)}


def build_inputs(data: CloseData, report: CloseReport, t: Thresholds = Thresholds()) -> MemoInputs:
    findings = valid_findings(build_index(data), report)
    movements = {m.code: m for m in before_after(data, findings, t)}
    labels = {a.account: a for a in report.assessments}
    rows = [r for r in screen(data.tb_prev, data.tb_curr, t.pct, t.abs) if r.flagged]
    accounts = tuple(AccountFacts(
        r, labels[r.code].label, sum(f.impact_on(r.code) for f in findings if r.code in f.accounts),
        movements[r.code], tuple((d.key, d.delta) for d in build_bridge(data, r).drivers[:TOP_DRIVERS]),
        labels[r.code].note) for r in rows)
    pl = {r.code for r in data.tb_curr if r.statement == "PL"}
    impact = sum(ln.net for f in findings for ln in f.proposed_entry if ln.account in pl)
    return MemoInputs(data.prev_period, data.curr_period, t, accounts, findings, tuple(movements.values()), -impact,
                      {r.code: r.name for r in data.tb_curr})


def facts_of(inputs: MemoInputs) -> Facts:
    amounts = {inputs.t.abs, inputs.profit_impact}
    percents = {inputs.t.pct * 100}
    for a in inputs.accounts:
        amounts |= {a.row.prev, a.row.curr, a.row.delta, a.explained, a.after.proforma, a.after.delta_after}
        amounts |= {d for _, d in a.drivers}
        if a.row.pct is not None:
            percents.add(a.row.pct * 100)
    for f in inputs.findings:
        amounts |= {f.amount} | {ln.debit or ln.credit for ln in f.proposed_entry}
    for m in inputs.movements:
        amounts |= {m.prev, m.curr, m.proforma, m.delta_after}
    years = {int(p[:4]) for p in (inputs.prev_period, inputs.curr_period)}
    integers = {int(a.row.code) for a in inputs.accounts if a.row.code.isdigit()} | \
        {int(m.code) for m in inputs.movements if m.code.isdigit()} | set(inputs.counts.values()) | years
    return Facts(frozenset(amounts), frozenset(round(p, 4) for p in percents), frozenset(integers))


def money(n: int) -> str:
    return f"{inr(n)} ({inr_short(n)})"


def movement(row: FluxRow) -> str:
    """Direction in plain words, by size: a credit balance growing more negative is a rise."""
    verb = "rose" if abs(row.curr) > abs(row.prev) else "fell"
    return f"{verb} from {inr_short(abs(row.prev))} to {inr_short(abs(row.curr))}"


def what_fix_does(f: Finding, names: dict[str, str]) -> str:
    def acct(code: str) -> str:
        return f"{code} {names.get(code, '')}".strip()
    if len(f.proposed_entry) == 2:
        dr, cr = sorted(f.proposed_entry, key=lambda ln: -ln.debit)
        return f"{WHY[f.type]}; the fix moves {inr(dr.debit)} from {acct(cr.account)} to {acct(dr.account)}"
    lines = "; ".join(f"{'Dr' if ln.debit else 'Cr'} {acct(ln.account)} {inr(ln.debit or ln.credit)}"
                      for ln in f.proposed_entry)
    return f"{WHY[f.type]}; correcting entry {lines}"


def fact_sheet(inputs: MemoInputs) -> dict[str, Any]:
    """What the model sees. Notes from an earlier model pass keep only sentences whose numbers ground."""
    facts = facts_of(inputs)
    return {
        "periods": {"previous": inputs.prev_period, "current": inputs.curr_period},
        "thresholds": {"amount": money(inputs.t.abs), "percent": f"{inputs.t.pct:.0%}"},
        "counts": inputs.counts,
        "profit_impact_of_corrections": money(inputs.profit_impact),
        "accounts": [{
            "code": a.row.code, "name": a.row.name, "statement": a.row.statement, "label": a.label,
            "previous": money(a.row.prev), "current": money(a.row.curr), "change": money(a.row.delta),
            "movement": movement(a.row), "change_pct": "new" if a.row.pct is None else f"{a.row.pct:+.1%}",
            "caused_by_errors": money(a.explained), "change_after_corrections": money(a.after.delta_after),
            "still_flagged_after_corrections": a.after.flagged_after,
            "top_drivers": [{"driver": k, "contribution": money(d)} for k, d in a.drivers],
            "investigator_note": strip_ungrounded(a.note, facts)} for a in inputs.accounts],
        "corrections": [{"journal": ",".join(f.je_ids), "error": f.type, "accounts": list(f.accounts),
                         "amount": money(f.amount), "what_the_fix_does": what_fix_does(f, inputs.names)}
                        for f in inputs.findings],
        "accounts_needing_review": [f"{a.row.code} {a.row.name}" for a in inputs.review],
        "accounts_still_unexplained_after_corrections": [f"{a.row.code} {a.row.name}" for a in inputs.residual],
    }
