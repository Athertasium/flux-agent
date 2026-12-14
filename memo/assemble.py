"""Lay out the CFO memo: code renders every table and figure, the model's prose fills the gaps."""
from __future__ import annotations

from dataclasses import dataclass, field

from core.findings import Finding
from core.formatting import inr, inr_short, pct
from memo.facts import MemoInputs

LABEL_TEXT = {"booking_error": "Booking error", "mixed": "Error + real change", "business_change": "Business change",
              "knock_on": "Knock-on", "normal_volatility": "Normal volatility"}


@dataclass(frozen=True)
class MemoProse:
    headline: tuple[str, ...] = ()
    comments: dict[str, str] = field(default_factory=dict)  # account code -> one or two sentences
    review_note: str = ""
    residual_note: str = ""


def _entry(f: Finding) -> str:
    return "; ".join(f"{'Dr' if ln.debit else 'Cr'} {ln.account} {inr(ln.debit or ln.credit)}"
                     for ln in f.proposed_entry)


def _movements(inputs: MemoInputs, prose: MemoProse) -> list[str]:
    lines = ["| Account | Previous | Current | Change | % | Cause | Commentary |", "|---|---:|---:|---:|---:|---|---|"]
    for a in sorted(inputs.accounts, key=lambda a: -abs(a.row.delta)):
        lines.append(f"| {a.row.code} {a.row.name} | {inr_short(a.row.prev)} | {inr_short(a.row.curr)} | "
                     f"{inr_short(a.row.delta)} | {pct(a.row.pct)} | {LABEL_TEXT[a.label]} | "
                     f"{prose.comments.get(a.row.code, '').replace('|', '/')} |")
    return lines


def _corrections(inputs: MemoInputs) -> list[str]:
    if not inputs.findings:
        return ["No booking errors found."]
    lines = ["| Journal | Error | Accounts | Amount | Correcting entry |", "|---|---|---|---:|---|"]
    lines += [f"| {', '.join(f.je_ids)} | {f.type.replace('_', ' ')} | {', '.join(f.accounts)} | {inr(f.amount)} | "
              f"{_entry(f)} |" for f in inputs.findings]
    c = inputs.counts
    word = "raise" if inputs.profit_impact >= 0 else "lower"
    lines += ["", f"The corrections {word} profit by {inr(abs(inputs.profit_impact))}. Flagged accounts: "
                  f"{c['flagged_accounts']} before corrections, {c['flagged_after_corrections']} after "
                  f"({c['cleared_by_corrections']} cleared, {c['newly_flagged_by_corrections']} newly flagged)."]
    return lines


def _review(inputs: MemoInputs, prose: MemoProse) -> list[str]:
    items = [f"- {a.row.code} {a.row.name}: {LABEL_TEXT[a.label].lower()}, change after corrections "
             f"{inr(a.after.delta_after)}" for a in inputs.review]
    return (items or ["- None."]) + ([""] + [prose.review_note] if prose.review_note else [])


def _residual(inputs: MemoInputs, prose: MemoProse) -> list[str]:
    items = [f"- {a.row.code} {a.row.name}: {inr(a.after.delta_after)} still moves after corrections"
             for a in inputs.residual]
    return (items or ["- Every error-driven movement is cleared by the corrections."]) + \
        ([""] + [prose.residual_note] if prose.residual_note else [])


def render(inputs: MemoInputs, prose: MemoProse) -> str:
    out = [f"# Flux memo: {inputs.curr_period} vs {inputs.prev_period}", "", "## Headline", ""]
    out += [f"- {h}" for h in prose.headline] or ["- (no headline)"]
    out += ["", "## Significant movements", ""] + _movements(inputs, prose)
    out += ["", "## Booking errors and proposed corrections", ""] + _corrections(inputs)
    out += ["", "## Items needing review", ""] + _review(inputs, prose)
    out += ["", "## Residual and unexplained", ""] + _residual(inputs, prose)
    return "\n".join(out) + "\n"
