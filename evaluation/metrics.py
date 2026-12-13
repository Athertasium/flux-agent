"""Aggregate DatasetScores into the headline metrics (micro-averaged across datasets)."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

from core.findings import ERROR_TYPES
from evaluation.score import DatasetScore


def _ratio(num: int, den: int) -> float | None:
    return None if den == 0 else round(num / den, 4)


def _sum_usage(scores: Sequence[DatasetScore]) -> dict[str, int]:
    total: dict[str, int] = defaultdict(int)
    for s in scores:
        for k, v in s.usage:
            total[k] += v
    return dict(total)


def summarise(scores: Sequence[DatasetScore]) -> dict[str, Any]:
    errors = [e for s in scores for e in s.errors]
    in_scope = [e for e in errors if e.in_scope]
    detected = [e for e in errors if e.detected]
    findings = [f for s in scores for f in s.findings]
    accounts = [a for s in scores for a in s.accounts]
    not_errorish = [a for a in accounts if not a.expected_errorish]
    errorish = [a for a in accounts if a.expected_errorish]
    return {
        "datasets": len(scores),
        "errors_planted": len(errors),
        "errors_in_scope": len(in_scope),
        "recall_in_scope": _ratio(sum(e.detected for e in in_scope), len(in_scope)),
        "recall_all": _ratio(len(detected), len(errors)),
        "findings": len(findings),
        "false_findings": sum(f.matched_error is None for f in findings),
        "precision": _ratio(sum(f.matched_error is not None for f in findings), len(findings)),
        "type_accuracy": _ratio(sum(e.type_correct for e in detected), len(detected)),
        "entry_exact": _ratio(sum(e.entry_exact for e in detected), len(detected)),
        "entries_valid": _ratio(sum(s.entries_total - s.entries_invalid for s in scores),
                                sum(s.entries_total for s in scores)),
        "misstatement_removed": _ratio(sum(s.misstatement_before - s.misstatement_after for s in scores),
                                       sum(s.misstatement_before for s in scores)),
        "flagged_accounts": len(accounts),
        "label_accuracy": _ratio(sum(a.expected == a.predicted for a in accounts), len(accounts)),
        "error_vs_not_accuracy": _ratio(sum(a.expected_errorish == a.predicted_errorish for a in accounts),
                                        len(accounts)),
        "false_alarm_rate": _ratio(sum(a.predicted_errorish for a in not_errorish), len(not_errorish)),
        "missed_error_account_rate": _ratio(sum(not a.predicted_errorish for a in errorish), len(errorish)),
        "usage": _sum_usage(scores),
        "recall_in_scope_by_type": {
            t: _ratio(sum(e.detected for e in in_scope if e.type == t), sum(e.type == t for e in in_scope))
            for t in ERROR_TYPES},
    }


def by_difficulty(scores: Sequence[DatasetScore]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[DatasetScore]] = defaultdict(list)
    for s in scores:
        groups[s.difficulty].append(s)
    order = ("easy", "medium", "hard")
    out = {d: summarise(groups[d]) for d in order if d in groups}
    out["all"] = summarise(scores)
    return out
