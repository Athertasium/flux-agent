"""Post the valid correcting entries to get a pro-forma trial balance, then re-run the flux (milestone 5).

Usage:  python -m corrections.proforma data/seed42_medium

Uses the rules baseline's findings; the agent prints the same table for its own findings.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from baselines import rules
from core.findings import Finding
from core.flux import Thresholds, screen
from core.formatting import inr
from core.loader import CloseData, load_close
from core.tb import TBRow, apply_entry
from corrections.validate import check_report
from detectors.index import build_index


@dataclass(frozen=True)
class Movement:
    code: str
    name: str
    prev: int
    curr: int
    proforma: int
    flagged_before: bool
    flagged_after: bool

    @property
    def delta_before(self) -> int:
        return self.curr - self.prev

    @property
    def delta_after(self) -> int:
        return self.proforma - self.prev


def proforma_tb(tb: Sequence[TBRow], findings: Iterable[Finding]) -> tuple[TBRow, ...]:
    """A new TB with every finding's correcting entry posted into the period; the input is not changed."""
    out = tuple(tb)
    for f in findings:
        out = apply_entry(out, f.proposed_entry)
    return out


def before_after(data: CloseData, findings: Sequence[Finding], t: Thresholds) -> tuple[Movement, ...]:
    """Accounts flagged before or after the corrections, or moved by them."""
    before = screen(data.tb_prev, data.tb_curr, t.pct, t.abs)
    after = {r.code: r for r in screen(data.tb_prev, proforma_tb(data.tb_curr, findings), t.pct, t.abs)}
    rows = (Movement(b.code, b.name, b.prev, b.curr, after[b.code].curr, b.flagged, after[b.code].flagged)
            for b in before)
    return tuple(m for m in rows if m.flagged_before or m.flagged_after or m.proforma != m.curr)


def _flag(flagged: bool) -> str:
    return "flagged" if flagged else "-"


def to_markdown(rows: Sequence[Movement]) -> str:
    lines = ["| Account | Prev | Current | Pro-forma | Delta before | Delta after | Before | After |",
             "|---|---:|---:|---:|---:|---:|---|---|"]
    lines += [f"| {m.code} {m.name} | {inr(m.prev)} | {inr(m.curr)} | {inr(m.proforma)} | {inr(m.delta_before)} "
              f"| {inr(m.delta_after)} | {_flag(m.flagged_before)} | {_flag(m.flagged_after)} |" for m in rows]
    cleared = sum(m.flagged_before and not m.flagged_after for m in rows)
    new = sum(m.flagged_after and not m.flagged_before for m in rows)
    lines += ["", f"{sum(m.flagged_before for m in rows)} accounts flagged before corrections, "
                  f"{sum(m.flagged_after for m in rows)} after: {cleared} cleared, {new} newly flagged "
                  "(accounts the corrections move amounts into)."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Pro-forma TB and before/after flux for a close folder.")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data = load_close(args.folder)
    report = rules.investigate(data)
    checks = check_report(build_index(data), report)
    for c in checks:
        print(f"{'ok     ' if c.ok else 'INVALID'} {','.join(c.je_ids)}  {'; '.join(c.problems)}")
    valid = [f for f, c in zip(report.findings, checks) if c.ok]
    print(f"\n{len(valid)}/{len(checks)} correcting entries valid and posted.\n")
    print(to_markdown(before_after(data, valid, Thresholds())))


if __name__ == "__main__":
    main()
