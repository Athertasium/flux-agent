"""Score one CloseReport against one answer key.

Matching: a finding matches a planted error when they share a journal id. The type does not
have to agree for a match (type accuracy is reported separately). A finding that matches no
error is a false finding.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.findings import ERRORISH_LABELS, CloseReport, EntryLine, Finding, net_of


@dataclass(frozen=True)
class ErrorResult:
    error_id: str
    type: str
    in_scope: bool
    detected: bool
    type_correct: bool
    entry_exact: bool


@dataclass(frozen=True)
class FindingResult:
    je_ids: tuple[str, ...]
    type: str
    confidence: float
    matched_error: str | None


@dataclass(frozen=True)
class AccountResult:
    account: str
    expected: str
    predicted: str

    @property
    def expected_errorish(self) -> bool:
        return self.expected in ERRORISH_LABELS

    @property
    def predicted_errorish(self) -> bool:
        return self.predicted in ERRORISH_LABELS


@dataclass(frozen=True)
class DatasetScore:
    seed: int
    difficulty: str
    errors: tuple[ErrorResult, ...]
    findings: tuple[FindingResult, ...]
    accounts: tuple[AccountResult, ...]
    usage: tuple[tuple[str, int], ...] = ()


def _answer_entry(rows: list[dict[str, Any]]) -> dict[str, int]:
    return net_of(EntryLine(r["account_code"], r["debit"], r["credit"]) for r in rows)


def _match(f: Finding, errors: list[dict[str, Any]]) -> dict[str, Any] | None:
    ids = set(f.je_ids)
    return next((e for e in errors if ids & set(e["je_ids"])), None)


def score(report: CloseReport, key: dict[str, Any]) -> DatasetScore:
    errors = key["errors"]
    matches = {id(f): _match(f, errors) for f in report.findings}
    error_results = []
    for e in errors:
        hits = [f for f in report.findings if matches[id(f)] is e]
        best = max(hits, key=lambda f: (f.type == e["type"], f.confidence), default=None)
        error_results.append(ErrorResult(
            error_id=e["error_id"], type=e["type"], in_scope=e["in_flux_scope"], detected=best is not None,
            type_correct=best is not None and best.type == e["type"],
            entry_exact=best is not None and net_of(best.proposed_entry) == _answer_entry(e["correct_entry"])))
    finding_results = tuple(FindingResult(f.je_ids, f.type, f.confidence,
                                          matches[id(f)]["error_id"] if matches[id(f)] else None)
                            for f in report.findings)
    expected = {f["account_code"]: f["expected_label"] for f in key["flux_flags"]}
    predicted = {a.account: a.label for a in report.assessments}
    missing = set(expected) - set(predicted)
    if missing:
        raise ValueError(f"report has no assessment for flagged accounts {sorted(missing)}")
    account_results = tuple(AccountResult(a, expected[a], predicted[a]) for a in sorted(expected))
    return DatasetScore(key["meta"]["seed"], key["meta"]["difficulty"], tuple(error_results), finding_results,
                        account_results, report.usage)
