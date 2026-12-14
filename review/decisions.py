"""The controller's accept/reject decision on each proposed correcting entry.

Decisions are keyed by the journal ids the entry corrects (stable across re-runs of the same close) and saved
as JSON next to the outputs. An entry is posted to the pro-forma TB when code found it valid and the
controller has not rejected it, so the first export shows every valid proposal and review only removes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from core.findings import Finding
from corrections.validate import EntryCheck

STATUSES = ("pending", "accepted", "rejected")


@dataclass(frozen=True)
class Decision:
    status: str = "pending"
    note: str = ""

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"unknown review status {self.status!r}; use one of {STATUSES}")


Decisions = Mapping[str, Decision]


def key_of(f: Finding) -> str:
    return ",".join(f.je_ids)


def status_of(f: Finding, decisions: Decisions) -> Decision:
    return decisions.get(key_of(f), Decision())


def decide(decisions: Decisions, f: Finding, status: str, note: str = "") -> dict[str, Decision]:
    """A new mapping with this entry's decision set; the input is not changed."""
    return {**decisions, key_of(f): Decision(status, note)}


def is_posted(check: EntryCheck, decision: Decision) -> bool:
    return check.ok and decision.status != "rejected"


def posted_findings(findings: Sequence[Finding], checks: Sequence[EntryCheck],
                    decisions: Decisions) -> tuple[Finding, ...]:
    return tuple(f for f, c in zip(findings, checks) if is_posted(c, status_of(f, decisions)))


def load_decisions(path: Path) -> dict[str, Decision]:
    """Missing file means nothing reviewed yet; a malformed one is an error, never silently ignored."""
    path = Path(path)
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path.name}: expected an object of journal ids -> decision")
    return {str(k): Decision(str(v.get("status", "pending")), str(v.get("note", ""))) for k, v in raw.items()}


def save_decisions(decisions: Decisions, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {k: {"status": d.status, "note": d.note} for k, d in sorted(decisions.items())}
    path.write_text(json.dumps(body, indent=2, ensure_ascii=False), encoding="utf-8")
