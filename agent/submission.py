"""The model's final answer for one account, and the code that validates it.

The model names the error type and the journal (plus a target account or true amount where the
type needs one). Code builds the correcting entry. If anything does not fit, the problems go
back to the model to fix and resubmit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.findings import ACCOUNT_LABELS, ERROR_TYPES, EntryLine, Finding
from detectors.fixes import (FixError, misstated_accounts, move_to_prepaid, reclass, rekey_amount,
                             reverse_accrual, reverse_journal)
from detectors.index import Index

DRIVER_CATEGORIES = ("business_change", "booking_error", "knock_on", "normal_volatility", "unexplained")

SUBMIT_TOOL: dict[str, Any] = {
    "name": "submit_account_review",
    "description": "Submit the finished review of the account. Call exactly once, after investigating. "
                   "Do not state amounts: code computes every number, including correcting entries.",
    "input_schema": {
        "type": "object", "additionalProperties": False,
        "required": ["account_code", "label", "summary", "drivers", "errors"],
        "properties": {
            "account_code": {"type": "string"},
            "label": {"type": "string", "enum": list(ACCOUNT_LABELS)},
            "summary": {"type": "string", "description": "1-3 sentences a controller could put in a CFO memo"},
            "drivers": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["description", "category"],
                "properties": {"description": {"type": "string"},
                               "category": {"type": "string", "enum": list(DRIVER_CATEGORIES)},
                               "je_ids": {"type": "array", "items": {"type": "string"}}}}},
            "errors": {"type": "array", "description": "Booking errors to correct. Empty if none.", "items": {
                "type": "object", "additionalProperties": False,
                "required": ["type", "je_id", "confidence", "reasoning"],
                "properties": {
                    "type": {"type": "string", "enum": list(ERROR_TYPES)},
                    "je_id": {"type": "string", "description": "the wrong journal: the second posting for a "
                              "duplicate, the unreversed accrual itself for accrual_not_reversed"},
                    "reclass_to_account": {"type": "string", "description": "misclassification only"},
                    "true_net_amount": {"type": "integer", "description": "transposition only: correct net amount"},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "reasoning": {"type": "string"}}}},
        },
    },
}


@dataclass(frozen=True)
class Driver:
    description: str
    category: str
    je_ids: tuple[str, ...]


@dataclass(frozen=True)
class AccountReview:
    account: str
    label: str
    summary: str
    drivers: tuple[Driver, ...]
    findings: tuple[Finding, ...]


class SubmissionError(ValueError):
    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("; ".join(problems))


def _entry(ix: Index, e: dict[str, Any]) -> tuple[EntryLine, ...]:
    j = ix.journals.get(e.get("je_id", ""))
    if j is None:
        raise FixError(f"no journal {e.get('je_id')!r}")
    kind = e["type"]
    if kind == "duplicate":
        return reverse_journal(j)
    if kind == "wrong_period":
        return move_to_prepaid(ix, j)
    if kind == "accrual_not_reversed":
        if j.period != ix.prev:
            raise FixError(f"{j.je_id} is not a {ix.prev} journal; give the unreversed accrual itself")
        return reverse_accrual(ix, j)
    if kind == "misclassification":
        if not e.get("reclass_to_account"):
            raise FixError("misclassification needs reclass_to_account")
        return reclass(ix, j, e["reclass_to_account"])
    if not isinstance(e.get("true_net_amount"), int):
        raise FixError("transposition needs true_net_amount (whole rupees)")
    return rekey_amount(ix, j, e["true_net_amount"])


def _finding(ix: Index, e: dict[str, Any], entry: tuple[EntryLine, ...]) -> Finding:
    j = ix.journals[e["je_id"]]
    accounts = misstated_accounts(j, entry)
    amount = max((ln.debit or ln.credit) for ln in entry if ln.account in accounts)
    return Finding(type=e["type"], je_ids=(j.je_id,), accounts=accounts, amount=amount,
                   confidence=float(e["confidence"]), evidence=e["reasoning"], proposed_entry=entry,
                   detector="agent")


def check_error(ix: Index, e: dict[str, Any], where: str) -> tuple[Finding | None, str | None]:
    """One submitted error -> (finding, None), or (None, problem). Code builds the entry from the journal."""
    if e.get("type") not in ERROR_TYPES:
        return None, f"{where}.type must be one of {list(ERROR_TYPES)}"
    try:
        confidence_ok = 0 <= float(e.get("confidence", -1)) <= 1
    except (TypeError, ValueError):
        confidence_ok = False
    if not confidence_ok:
        return None, f"{where}.confidence must be between 0 and 1"
    try:
        return _finding(ix, e, _entry(ix, e)), None
    except FixError as exc:
        return None, f"{where} ({e.get('type')} {e.get('je_id')}): {exc}"


def parse_submission(ix: Index, account: str, args: dict[str, Any]) -> AccountReview:
    problems: list[str] = []
    if args.get("account_code") != account:
        problems.append(f"account_code must be {account}")
    if args.get("label") not in ACCOUNT_LABELS:
        problems.append(f"label must be one of {list(ACCOUNT_LABELS)}")
    findings = []
    for i, e in enumerate(args.get("errors") or []):
        finding, problem = check_error(ix, e, f"errors[{i}]")
        if finding:
            findings.append(finding)
        if problem:
            problems.append(problem)
    drivers = tuple(Driver(d.get("description", ""), d.get("category", "unexplained"), tuple(d.get("je_ids") or ()))
                    for d in args.get("drivers") or [])
    bad = [d.category for d in drivers if d.category not in DRIVER_CATEGORIES]
    if bad:
        problems.append(f"unknown driver categories {bad}")
    if args.get("label") in ("booking_error", "mixed") and not findings and not problems:
        problems.append(f"label {args.get('label')} needs at least one entry in errors")
    if problems:
        raise SubmissionError(problems)
    return AccountReview(account, args["label"], args.get("summary", ""), drivers, tuple(findings))
