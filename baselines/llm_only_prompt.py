"""What the LLM-only baseline sees: the whole close as text in one prompt, and the one tool it may call.

Nothing is summarised for it beyond the flux screen: every GL line is there, one journal per line
(`je_id date source counterparty doc_no | narration | account signed_amount; ...`), so the comparison with
the tool-using agent tests reasoning over raw evidence, not access to it.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from agent.submission import SUBMIT_TOOL
from core.findings import ACCOUNT_LABELS
from core.flux import FluxRow, Thresholds
from core.formatting import inr, pct
from core.loader import CloseData, GLLine

SYSTEM = """You are a senior accountant doing month-end flux analysis for an Indian company (amounts in INR).
You are given the whole close: both trial balances, the vendor master and every general-ledger journal for
the previous and current month. A flux screen flagged some accounts because they moved by at least the
absolute AND percentage thresholds. For every flagged account, decide why it moved, find any booking errors,
and submit the whole review with one call to submit_close_review. You have no other tools.

Conventions
- Amounts are whole rupees. Debit positive, credit negative: revenue and liabilities are negative.
- P&L accounts compare the month's activity; balance-sheet accounts compare closing balances.

Booking error types (code computes each fix from the journal you name; never state amounts)
- duplicate: the same bill posted twice. Name the SECOND posting.
- wrong_period: a bill for a later month booked this month. The fix moves it to prepaid expenses.
- misclassification: posted to the wrong account. Give reclass_to_account (usually the vendor's default).
- accrual_not_reversed: last month's accrual was not reversed this month. Name last month's ACCRUAL journal.
- transposition: digits keyed in the wrong order. Give true_net_amount, only with clear evidence of the
  intended amount (a fixed fee in the vendor's history, an amount in the narration).

Account labels (one per flagged account)
- booking_error: the movement is explained by booking errors.
- mixed: booking errors plus a real business change.
- business_change: a real change in the business (new hires, price rise, new customer, one-off cost).
- knock_on: a control or working-capital account that moves because of activity elsewhere.
- normal_volatility: ordinary month-to-month noise, nothing to explain.

Report an error only with evidence in the journals. A false error costs the controller's trust."""

CLOSE_TOOL: dict[str, Any] = {
    "name": "submit_close_review",
    "description": "Submit the review of every flagged account and every booking error, once. "
                   "Do not state amounts: code computes every number, including correcting entries.",
    "input_schema": {
        "type": "object", "additionalProperties": False, "required": ["accounts", "errors"],
        "properties": {
            "accounts": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["account_code", "label", "summary"],
                "properties": {"account_code": {"type": "string"},
                               "label": {"type": "string", "enum": list(ACCOUNT_LABELS)},
                               "summary": {"type": "string", "description": "1-2 sentences, the cause"}}}},
            "errors": SUBMIT_TOOL["input_schema"]["properties"]["errors"],
        },
    },
}


def _journal_line(lines: list[GLLine]) -> str:
    h = lines[0]
    doc = "" if h.doc_date in (None, h.posting_date) else f" doc-date {h.doc_date}"
    parts = []
    for ln in lines:
        extra = [x for x in (ln.counterparty if ln.counterparty != h.counterparty else "",
                             ln.narration if ln.narration != h.narration else "") if x]
        parts.append(f"{ln.account_code} {ln.net:+d}" + (f" [{' / '.join(extra)}]" if extra else ""))
    return f"{h.je_id} {h.posting_date} {h.source} {h.counterparty or '-'} {h.doc_no or '-'}{doc} | " \
           f"{h.narration} | " + "; ".join(parts)


def render_gl(data: CloseData) -> str:
    """Every GL line, grouped by journal in posting order. Lossless for what the agent's tools expose."""
    journals: dict[str, list[GLLine]] = defaultdict(list)
    for ln in data.gl:
        journals[ln.je_id].append(ln)
    return "\n".join(_journal_line(lines) for lines in journals.values())


def _tb(data: CloseData) -> str:
    prev = {r.code: r for r in data.tb_prev}
    rows = [f"{r.code} | {r.name} | {r.statement} | {prev[r.code].activity:+d} | {prev[r.code].closing:+d} | "
            f"{r.activity:+d} | {r.closing:+d}" for r in data.tb_curr]
    return f"code | name | BS/PL | {data.prev_period} activity | {data.prev_period} closing | " \
           f"{data.curr_period} activity | {data.curr_period} closing\n" + "\n".join(rows)


def _vendors(data: CloseData) -> str:
    return "code | name | default GL account | GST | TDS | terms days\n" + "\n".join(
        f"{v.code} | {v.name} | {v.default_account} | {v.gst_rate} | {v.tds_rate} | {v.terms_days}"
        for v in data.vendors)


def _flagged(rows: list[FluxRow], t: Thresholds) -> str:
    head = f"Thresholds: |change| >= {inr(t.abs)} AND >= {t.pct:.0%} of previous (or previous = 0).\n" \
           "code | name | basis | previous | current | change | % | reason\n"
    return head + "\n".join(f"{r.code} | {r.name} | {r.basis} | {r.prev:+d} | {r.curr:+d} | {r.delta:+d} | "
                            f"{pct(r.pct)} | {r.reason}" for r in rows)


def opening_message(data: CloseData, flagged: list[FluxRow], t: Thresholds) -> str:
    return (f"Close: {data.curr_period} vs {data.prev_period}.\n\n## Flagged accounts\n{_flagged(flagged, t)}\n\n"
            f"## Trial balance\n{_tb(data)}\n\n## Vendor master\n{_vendors(data)}\n\n"
            f"## General ledger, one journal per line\n"
            f"je_id date source counterparty doc_no | narration | account signed_amount; ...\n{render_gl(data)}\n\n"
            f"Review all {len(flagged)} flagged accounts and call submit_close_review.")
