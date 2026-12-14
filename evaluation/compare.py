"""Held-out report (milestone 7): one method's metrics on generator A (tuned on) next to B (held out).

Usage:  python -m evaluation.compare evaluation/results/ab/A/rules.json evaluation/results/ab/B/rules.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evaluation.run import HEADLINE, _fmt

TYPES = ("duplicate", "wrong_period", "misclassification", "accrual_not_reversed", "transposition")


def _gap(a: Any, b: Any) -> str:
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return "-"
    d = b - a
    return f"{d:+.1%}" if isinstance(a, float) or isinstance(b, float) else f"{d:+d}"


def compare(a: dict[str, Any], b: dict[str, Any], title: str) -> str:
    a, b = a["all"], b["all"]
    lines = [f"# {title}: generator A (tuned on) vs B (held out)", "",
             f"A: {a['datasets']} datasets, B: {b['datasets']} datasets.", "",
             "| Metric | A | B | B - A |", "|---|---:|---:|---:|"]
    lines += [f"| {label} | {_fmt(a[k])} | {_fmt(b[k])} | {_gap(a[k], b[k])} |" for k, label in HEADLINE]
    lines += ["", "**Recall in scope, by error type**", "", "| Type | A | B | B - A |", "|---|---:|---:|---:|"]
    ra, rb = a["recall_in_scope_by_type"], b["recall_in_scope_by_type"]
    lines += [f"| {t} | {_fmt(ra.get(t))} | {_fmt(rb.get(t))} | {_gap(ra.get(t), rb.get(t))} |" for t in TYPES]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generator A vs B for one method's results.")
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    report = compare(json.loads(args.a.read_text(encoding="utf-8")), json.loads(args.b.read_text(encoding="utf-8")),
                     args.a.stem)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
