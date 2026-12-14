"""Save and reload a CloseReport as JSON, so a costly agent run can be reviewed and re-exported offline."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from core.findings import AccountAssessment, CloseReport, EntryLine, Finding


def report_to_dict(report: CloseReport) -> dict[str, Any]:
    return {"method": report.method, "usage": dict(report.usage), "notes": list(report.notes),
            "assessments": [asdict(a) for a in report.assessments],
            "findings": [asdict(f) for f in report.findings]}


def _finding(d: dict[str, Any]) -> Finding:
    entry = tuple(EntryLine(str(ln["account"]), int(ln.get("debit", 0)), int(ln.get("credit", 0)))
                  for ln in d["proposed_entry"])
    return Finding(type=d["type"], je_ids=tuple(d["je_ids"]), accounts=tuple(d["accounts"]), amount=int(d["amount"]),
                   confidence=float(d["confidence"]), evidence=str(d.get("evidence", "")), proposed_entry=entry,
                   detector=str(d.get("detector", "")), related_je_ids=tuple(d.get("related_je_ids", ())))


def _assessment(d: dict[str, Any]) -> AccountAssessment:
    return AccountAssessment(account=str(d["account"]), label=d["label"], delta=int(d["delta"]),
                             explained_by_errors=int(d["explained_by_errors"]),
                             finding_je_ids=tuple(d.get("finding_je_ids", ())), note=str(d.get("note", "")))


def report_from_dict(d: dict[str, Any]) -> CloseReport:
    """Rebuilds the frozen dataclasses, so every Finding is re-checked (known type, balanced entry)."""
    try:
        return CloseReport(method=str(d["method"]), findings=tuple(_finding(f) for f in d["findings"]),
                           assessments=tuple(_assessment(a) for a in d["assessments"]),
                           usage=tuple((str(k), int(v)) for k, v in (d.get("usage") or {}).items()),
                           notes=tuple(str(n) for n in d.get("notes", ())))
    except (KeyError, TypeError) as exc:
        raise ValueError(f"not a close report: missing or malformed field {exc}") from exc


def save_report(report: CloseReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report_to_dict(report), indent=2, ensure_ascii=False), encoding="utf-8")


def load_report(path: Path) -> CloseReport:
    return report_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
