"""LLM-only baseline: the whole close in one prompt, no tools, one structured answer.

The middle row of the plan's comparison (rules only < LLM only < full agent). The model sees every GL line
at once and submits a label per flagged account and its booking errors as type + journal, exactly like the
agent; code builds and checks every correcting entry and sets booking_error vs mixed from the findings, as it
does for the agent. A submission that does not fit goes back with the problems (up to MAX_ATTEMPTS); after
that the valid parts are kept and every flagged account the model left unlabelled gets the rules label.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

from agent.investigate import final_label
from agent.loop import ModelClient, Usage
from agent.nvidia_client import NVIDIA_MODEL, NvidiaClient
from agent.submission import check_error
from baselines.llm_only_prompt import CLOSE_TOOL, SYSTEM, opening_message
from baselines.rules import assess
from core.findings import ACCOUNT_LABELS, AccountAssessment, CloseReport, Finding
from core.flux import FluxRow, Thresholds, screen
from core.loader import CloseData
from detectors.index import Index, build_index

METHOD = "llm-only"
MAX_ATTEMPTS = 3
MAX_TOKENS = 16_384
NUDGE = "Call submit_close_review with the review of every flagged account."


@dataclass(frozen=True)
class CloseSubmission:
    labels: dict[str, tuple[str, str]]  # account -> (label, summary)
    findings: tuple[Finding, ...]  # built by code, scoped to flagged accounts, one per journal
    problems: tuple[str, ...]
    out_of_scope: int  # valid findings dropped because they touch no flagged account


def _labels(accounts: Any, flagged: set[str], problems: list[str]) -> dict[str, tuple[str, str]]:
    labels: dict[str, tuple[str, str]] = {}
    for i, a in enumerate(accounts or []):
        code, label = str(a.get("account_code", "")), a.get("label")
        if code not in flagged:
            problems.append(f"accounts[{i}]: {code!r} is not a flagged account")
        elif label not in ACCOUNT_LABELS:
            problems.append(f"accounts[{i}] ({code}): label must be one of {list(ACCOUNT_LABELS)}")
        elif code in labels:
            problems.append(f"accounts[{i}]: {code} is reviewed twice")
        else:
            labels[code] = (label, str(a.get("summary", "")))
    missing = sorted(flagged - set(labels))
    if missing:
        problems.append(f"no review for flagged accounts {missing}")
    return labels


def parse_close(ix: Index, flagged: set[str], args: dict[str, Any]) -> CloseSubmission:
    problems: list[str] = []
    labels = _labels(args.get("accounts"), flagged, problems)
    best: dict[tuple[str, ...], Finding] = {}
    for i, e in enumerate(args.get("errors") or []):
        finding, problem = check_error(ix, e if isinstance(e, dict) else {}, f"errors[{i}]")
        if problem:
            problems.append(problem)
        elif finding and (finding.je_ids not in best or finding.confidence > best[finding.je_ids].confidence):
            best[finding.je_ids] = finding
    scoped = tuple(f for f in sorted(best.values(), key=lambda f: f.je_ids) if flagged & set(f.accounts))
    return CloseSubmission(labels, scoped, tuple(problems), len(best) - len(scoped))


def _submission(resp: Any) -> Any | None:
    return next((b for b in resp.content if getattr(b, "type", "") == "tool_use"
                 and b.name == CLOSE_TOOL["name"]), None)


def _retry(tool_use_id: str, problems: Sequence[str]) -> dict[str, Any]:
    text = "Rejected, fix these and resubmit the whole review: " + "; ".join(problems)
    return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_use_id, "content": text,
                                         "is_error": True}]}


def ask_model(client: ModelClient, model: str, data: CloseData, flagged: list[FluxRow], ix: Index, t: Thresholds,
              max_attempts: int = MAX_ATTEMPTS) -> tuple[CloseSubmission, int, Usage]:
    """(last parsed submission, attempts used, usage). Raises RuntimeError if the model never submits."""
    codes = {r.code for r in flagged}
    messages: list[dict[str, Any]] = [{"role": "user", "content": opening_message(data, flagged, t)}]
    usage, last = Usage(), None
    for attempt in range(1, max_attempts + 1):
        resp = client.create(model=model, max_tokens=MAX_TOKENS, system=[{"type": "text", "text": SYSTEM}],
                             tools=[CLOSE_TOOL], messages=messages)
        usage = usage.plus(resp.usage)
        messages.append({"role": "assistant", "content": resp.content})
        tu = _submission(resp)
        if tu is None:
            messages.append({"role": "user", "content": NUDGE})
            continue
        last = parse_close(ix, codes, dict(tu.input))
        if not last.problems:
            return last, attempt, usage
        messages.append(_retry(tu.id, last.problems))
    if last is None:
        raise RuntimeError(f"the model did not call {CLOSE_TOOL['name']} in {max_attempts} attempts")
    return last, max_attempts, usage


def _assessment(row: FluxRow, sub: CloseSubmission, t: Thresholds) -> AccountAssessment:
    if row.code not in sub.labels:
        a = assess(row, list(sub.findings), t)
        return AccountAssessment(a.account, a.label, a.delta, a.explained_by_errors, a.finding_je_ids,
                                 note="not reviewed by the model; rules label used")
    said, summary = sub.labels[row.code]
    label = final_label(row, said, sub.findings, t)
    relevant = [f for f in sub.findings if row.code in f.accounts]
    note = summary if label == said else f"{summary} [label {label} set by code; model said {said}]"
    return AccountAssessment(row.code, label, row.delta, sum(f.impact_on(row.code) for f in relevant),
                             tuple(j for f in relevant for j in f.je_ids), note=note)


def investigate(data: CloseData, client: ModelClient | None = None, model: str = NVIDIA_MODEL,
                t: Thresholds = Thresholds()) -> CloseReport:
    client = client or NvidiaClient()
    flagged = [r for r in screen(data.tb_prev, data.tb_curr, t.pct, t.abs) if r.flagged]
    sub, attempts, usage = ask_model(client, model, data, flagged, build_index(data), t)
    notes = [f"accepted after {attempts} attempts" if attempts > 1 else ""]
    if sub.problems:
        notes.append(f"{len(sub.problems)} problems left after {attempts} attempts; valid parts kept: "
                     + "; ".join(sub.problems[:5]))
    if sub.out_of_scope:
        notes.append(f"{sub.out_of_scope} findings outside the flagged accounts dropped")
    return CloseReport(method=f"{METHOD}:{model}", findings=sub.findings,
                       assessments=tuple(_assessment(r, sub, t) for r in flagged),
                       usage=tuple(asdict(usage).items()), notes=tuple(n for n in notes if n))
