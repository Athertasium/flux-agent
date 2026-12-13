"""Run the agent over every flagged account and assemble a CloseReport.

Usage:  python -m agent.investigate data/seed42_medium [--provider nvidia|anthropic] [--model NAME]
                                    [--accounts 6100,6500]

The default provider is NVIDIA (key from NVIDIA_API_KEY or .env.local, model from NVIDIA_MODEL).

Writes out/<folder>/agent_report.json. Scoring lives in evaluation/ (method "agent").
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from agent.loop import (ANTHROPIC_MODEL, DEFAULT_MODEL, AccountRun, AnthropicClient, ModelClient, Usage,
                        review_account)
from agent.nvidia_client import NvidiaClient
from agent.tools import ToolBox
from baselines.rules import assess, default_label, error_label
from core.findings import AccountAssessment, CloseReport, Finding
from core.flux import FluxRow, Thresholds, screen
from core.loader import CloseData, load_close
from corrections.proforma import before_after, to_markdown
from corrections.validate import check_report
from detectors import run_all
from detectors.index import build_index

DEFAULT_WORKERS = 4
CLAIMS_CHANGE = ("mixed", "business_change")  # agent labels that assert a real business change
PROVIDERS = {"nvidia": (NvidiaClient, DEFAULT_MODEL), "anthropic": (AnthropicClient, ANTHROPIC_MODEL)}


def merge_findings(runs: Sequence[AccountRun]) -> tuple[Finding, ...]:
    """The same journal may be reported from two accounts (e.g. 6610 and 1500): keep the most confident."""
    best: dict[tuple[str, ...], Finding] = {}
    for run in runs:
        for f in run.review.findings if run.review else ():
            if f.je_ids not in best or f.confidence > best[f.je_ids].confidence:
                best[f.je_ids] = f
    return tuple(sorted(best.values(), key=lambda f: f.je_ids))


def _assessment(row: FluxRow, run: AccountRun, findings: Sequence[Finding], fallback: Sequence[Finding],
                t: Thresholds) -> AccountAssessment:
    if run.review is None:
        a = assess(row, list(fallback), t)
        return AccountAssessment(a.account, a.label, a.delta, a.explained_by_errors, a.finding_je_ids,
                                 note=f"agent did not finish ({run.error}); rules label used")
    relevant = [f for f in findings if row.code in f.accounts]
    label = final_label(row, run.review.label, findings, t)
    note = run.review.summary if label == run.review.label else \
        f"{run.review.summary} [label {label} set by code; agent said {run.review.label}]"
    return AccountAssessment(row.code, label, row.delta, sum(f.impact_on(row.code) for f in relevant),
                             tuple(j for f in relevant for j in f.je_ids), note=note)


def final_label(row: FluxRow, agent_label: str, findings: Sequence[Finding], t: Thresholds) -> str:
    """Label consistent with the findings. An account an error touches is mixed only if the agent saw a real
    change AND the movement left after the errors still breaches; otherwise booking_error. The agent's
    judgement is kept for accounts no error touches (business change, knock-on or normal volatility)."""
    relevant = [f for f in findings if row.code in f.accounts]
    if relevant:
        rest_breaches = error_label(row, sum(f.impact_on(row.code) for f in relevant), t) == "mixed"
        return "mixed" if rest_breaches and agent_label in CLAIMS_CHANGE else "booking_error"
    return default_label(row) if agent_label in ("booking_error", "mixed") else agent_label


def _safe_review(client: ModelClient, model: str, box: ToolBox, row: FluxRow, t: Thresholds) -> AccountRun:
    """One account's API failure must not sink the whole close: it falls back to the rules label."""
    try:
        return review_account(client, model, box, row, t)
    except RuntimeError as exc:
        return AccountRun(row.code, None, 0, Usage(), error=f"model call failed: {exc}")


def investigate(data: CloseData, client: ModelClient | None = None, model: str = DEFAULT_MODEL,
                t: Thresholds = Thresholds(), workers: int = DEFAULT_WORKERS,
                accounts: Sequence[str] | None = None) -> CloseReport:
    client = client or NvidiaClient()
    ix = build_index(data)
    rows = screen(data.tb_prev, data.tb_curr, t.pct, t.abs)
    box = ToolBox(ix, {r.code: r for r in rows})
    flagged = [r for r in rows if r.flagged and (accounts is None or r.code in accounts)]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        runs = list(pool.map(lambda r: _safe_review(client, model, box, r, t), flagged))
    findings = merge_findings(runs)
    rule_findings = run_all(ix)
    assessments = tuple(_assessment(r, run, findings, rule_findings, t) for r, run in zip(flagged, runs))
    usage = sum((run.usage for run in runs), Usage())
    notes = tuple(f"{run.account}: {run.error}" for run in runs if run.error)
    return CloseReport(method=f"agent:{model}", findings=findings, assessments=assessments,
                       usage=tuple(asdict(usage).items()), notes=notes)


def report_json(report: CloseReport) -> dict:
    return {"method": report.method, "usage": dict(report.usage), "notes": list(report.notes),
            "assessments": [asdict(a) for a in report.assessments],
            "findings": [asdict(f) for f in report.findings]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the flux investigation agent on a close folder.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default="nvidia")
    parser.add_argument("--model", default="", help="default: NVIDIA_MODEL for nvidia, claude-opus-5-5 for anthropic")
    parser.add_argument("--accounts", default="", help="comma-separated account codes (default: all flagged)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--out", type=Path, default=Path("out"))
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # notes contain the rupee sign
    accounts = [a for a in args.accounts.split(",") if a] or None
    make_client, default_model = PROVIDERS[args.provider]
    data = load_close(args.folder)
    report = investigate(data, client=make_client(), model=args.model or default_model,
                         workers=args.workers, accounts=accounts)
    target = args.out / args.folder.name
    target.mkdir(parents=True, exist_ok=True)
    (target / "agent_report.json").write_text(json.dumps(report_json(report), indent=2, default=str),
                                              encoding="utf-8")
    for a in report.assessments:
        print(f"{a.account}  {a.label:<17} {a.note[:110]}")
    for f in report.findings:
        print(f"  ERROR {f.type:<21} {','.join(f.je_ids)}  conf {f.confidence:.2f}  {f.evidence[:90]}")
    checks = check_report(build_index(data), report)
    for f, c in zip(report.findings, checks):
        if not c.ok:
            print(f"  INVALID fix for {','.join(f.je_ids)}: {'; '.join(c.problems)}")
    valid = [f for f, c in zip(report.findings, checks) if c.ok]
    print("\nPro-forma (valid corrections posted):\n" + to_markdown(before_after(data, valid, Thresholds())))
    print(f"Usage: {dict(report.usage)}\nWrote {target / 'agent_report.json'}")


if __name__ == "__main__":
    main()
