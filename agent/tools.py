"""Read-only investigation tools the model can call, plus their JSON schemas.

Handlers return plain JSON-able dicts with integer rupee amounts (debit positive). Bad
arguments raise ToolError, whose message goes back to the model as an error result.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Any, Callable

from core.bridge import build_bridge
from core.flux import FluxRow
from detectors import run_all
from detectors.index import Index

MAX_LINES = 40


class ToolError(ValueError):
    pass


class ToolBox:
    def __init__(self, ix: Index, flux: dict[str, FluxRow]) -> None:
        self.ix = ix
        self.flux = flux
        self._signals = run_all(ix)

    # --- handlers -------------------------------------------------------------
    def get_account_bridge(self, account_code: str, top: int = 15) -> dict[str, Any]:
        row = self._row(account_code)
        b = build_bridge(self.ix.data, row, top=max(1, min(int(top), 40)))
        return {"account_code": row.code, "account_name": row.name, "statement": row.statement,
                "basis": row.basis, "prev": row.prev, "curr": row.curr, "delta": row.delta,
                "drivers": [asdict(d) for d in b.drivers]}

    def get_transactions(self, account_code: str, period: str = "curr", counterparty: str = "",
                         limit: int = 25) -> dict[str, Any]:
        self._row(account_code)
        periods = {"prev": [self.ix.prev], "curr": [self.ix.curr], "both": [self.ix.prev, self.ix.curr]}
        if period not in periods:
            raise ToolError("period must be 'prev', 'curr' or 'both'")
        lines = [ln for ln in self.ix.data.gl if ln.account_code == account_code and ln.period in periods[period]
                 and (not counterparty or counterparty.lower() in ln.counterparty.lower())]
        lines.sort(key=lambda ln: -abs(ln.net))
        cap = max(1, min(int(limit), MAX_LINES))
        return {"total_lines": len(lines), "shown": min(cap, len(lines)), "net_total": sum(ln.net for ln in lines),
                "lines": [self._line(ln) for ln in lines[:cap]]}

    def get_journal(self, je_id: str) -> dict[str, Any]:
        j = self.ix.journals.get(je_id)
        if j is None:
            raise ToolError(f"no journal {je_id}")
        return {"je_id": j.je_id, "posting_date": j.posting_date.isoformat(), "period": j.period,
                "source": j.source, "counterparty": j.counterparty, "doc_no": j.doc_no,
                "doc_date": j.doc_date.isoformat() if j.doc_date else "", "narration": j.narration,
                "lines": [{"account_code": ln.account_code, "account_name": ln.account_name, "debit": ln.debit,
                           "credit": ln.credit} for ln in j.lines]}

    def get_counterparty_history(self, name: str) -> dict[str, Any]:
        bills = [j for j in self.ix.bills() if j.counterparty.lower() == name.lower()]
        vendor = self.ix.vendors_by_name.get(bills[0].counterparty if bills else name)
        if not bills and vendor is None:
            raise ToolError(f"no vendor bills or master record for {name!r}")
        return {"vendor_master": None if vendor is None else asdict(vendor),
                "bills": [{"je_id": j.je_id, "posting_date": j.posting_date.isoformat(), "doc_no": j.doc_no,
                           "account_code": j.primary.account_code, "net_amount": j.primary.debit,
                           "narration": j.narration} for j in bills]}

    def get_rule_signals(self, account_code: str) -> dict[str, Any]:
        self._row(account_code)
        hits = [f for f in self._signals if account_code in f.accounts]
        return {"note": "Automated checks. They can be wrong or miss things; verify before relying on them.",
                "signals": [{"type": f.type, "je_ids": list(f.je_ids), "related_je_ids": list(f.related_je_ids),
                             "amount": f.amount, "confidence": f.confidence, "evidence": f.evidence}
                            for f in hits]}

    # --- helpers --------------------------------------------------------------
    def _row(self, account_code: str) -> FluxRow:
        row = self.flux.get(account_code)
        if row is None:
            raise ToolError(f"unknown account {account_code!r}")
        return row

    @staticmethod
    def _line(ln: Any) -> dict[str, Any]:
        return {"je_id": ln.je_id, "date": ln.posting_date.isoformat(), "period": ln.period, "source": ln.source,
                "counterparty": ln.counterparty, "doc_no": ln.doc_no, "debit": ln.debit, "credit": ln.credit,
                "narration": ln.narration}

    def dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        handlers: dict[str, Callable[..., dict[str, Any]]] = {
            "get_account_bridge": self.get_account_bridge, "get_transactions": self.get_transactions,
            "get_journal": self.get_journal, "get_counterparty_history": self.get_counterparty_history,
            "get_rule_signals": self.get_rule_signals}
        if name not in handlers:
            raise ToolError(f"unknown tool {name!r}")
        try:
            return handlers[name](**args)
        except TypeError as exc:
            raise ToolError(f"bad arguments for {name}: {exc}") from exc


def _schema(props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


_ACCOUNT = {"type": "string", "description": "Account code, e.g. '6100'"}

READ_TOOLS: list[dict[str, Any]] = [
    {"name": "get_account_bridge",
     "description": "Movement of one account split by counterparty, with document counts per month and "
                    "journal ids. Drivers always add up to the delta.",
     "input_schema": _schema({"account_code": _ACCOUNT, "top": {"type": "integer", "minimum": 1, "maximum": 40}},
                             ["account_code"])},
    {"name": "get_transactions",
     "description": "GL lines for one account, largest first. period: prev, curr or both.",
     "input_schema": _schema({"account_code": _ACCOUNT, "period": {"type": "string", "enum": ["prev", "curr", "both"]},
                              "counterparty": {"type": "string", "description": "substring filter"},
                              "limit": {"type": "integer", "minimum": 1, "maximum": MAX_LINES}}, ["account_code"])},
    {"name": "get_journal",
     "description": "Every line of one journal entry, with its header (date, source, document, narration).",
     "input_schema": _schema({"je_id": {"type": "string"}}, ["je_id"])},
    {"name": "get_counterparty_history",
     "description": "Vendor master record (default GL account, GST/TDS rates, terms) and every bill from this "
                    "vendor in both months.",
     "input_schema": _schema({"name": {"type": "string", "description": "exact vendor name"}}, ["name"])},
    {"name": "get_rule_signals",
     "description": "Findings from automated rule checks that touch this account. Treat as leads, not facts.",
     "input_schema": _schema({"account_code": _ACCOUNT}, ["account_code"])},
]
