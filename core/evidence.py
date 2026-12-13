"""Run the flux screen + bridges on a close folder and write the evidence pack.

Usage:  python -m core.evidence data/seed42_medium [--pct 0.10] [--abs 50000] [--out out]

Writes <out>/<folder>/flux_table.csv (every account) and evidence.json (flagged accounts with
their bridges). evidence.json is what the investigation agent (M4) starts from.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from core.bridge import DEFAULT_TOP, Bridge, build_bridge
from core.flux import FluxRow, Thresholds, screen
from core.formatting import inr, inr_short, pct
from core.loader import CloseData, load_close


def flux_record(r: FluxRow) -> dict[str, Any]:
    return {"account_code": r.code, "account_name": r.name, "statement": r.statement, "basis": r.basis,
            "prev": r.prev, "curr": r.curr, "delta": r.delta, "pct": None if r.pct is None else round(r.pct, 4),
            "flagged": r.flagged, "reason": r.reason}


def bridge_record(b: Bridge) -> dict[str, Any]:
    return {"delta": b.delta, "residual": b.residual, "drivers": [asdict(d) for d in b.drivers]}


def evidence_pack(data: CloseData, t: Thresholds = Thresholds(), top: int = DEFAULT_TOP) -> dict[str, Any]:
    rows = screen(data.tb_prev, data.tb_curr, t.pct, t.abs)
    flagged = [r for r in rows if r.flagged]
    return {
        "meta": {"prev_period": data.prev_period, "curr_period": data.curr_period, "pct_threshold": t.pct,
                 "abs_threshold": t.abs, "sign_convention": "debit positive, credit negative",
                 "accounts": len(rows), "flagged": len(flagged)},
        "flux": [flux_record(r) for r in rows],
        "flagged": [{**flux_record(r), "bridge": bridge_record(build_bridge(data, r, top))} for r in flagged],
    }


def render(pack: dict[str, Any]) -> str:
    m = pack["meta"]
    out = [f"Flux {m['prev_period']} -> {m['curr_period']}: {m['flagged']} of {m['accounts']} accounts flagged "
           f"(|delta| >= {inr(m['abs_threshold'])} and >= {m['pct_threshold']:.0%})", ""]
    for f in pack["flagged"]:
        out.append(f"{f['account_code']} {f['account_name']:<32} {inr_short(f['prev']):>12} -> "
                   f"{inr_short(f['curr']):>12}  {inr_short(f['delta']):>11} {pct(f['pct']):>8}  [{f['reason']}]")
        for d in f["bridge"]["drivers"][:4]:
            docs = f"{d['prev_docs']}->{d['curr_docs']} docs"
            out.append(f"      {d['key'][:38]:<38} {inr_short(d['delta']):>11}  {d['kind']:<9} {docs}")
    return "\n".join(out)


def write_pack(pack: dict[str, Any], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "evidence.json").write_text(json.dumps(pack, indent=2), encoding="utf-8")
    with (folder / "flux_table.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(pack["flux"][0]))
        writer.writeheader()
        writer.writerows(pack["flux"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Flux screen and variance bridges for a close folder.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pct", type=float, default=Thresholds().pct, help="e.g. 0.10 for 10%%")
    parser.add_argument("--abs", type=int, default=Thresholds().abs, help="minimum absolute change in rupees")
    parser.add_argument("--top", type=int, default=DEFAULT_TOP, help="drivers per account before 'other'")
    parser.add_argument("--out", type=Path, default=Path("out"))
    args = parser.parse_args()
    pack = evidence_pack(load_close(args.folder), Thresholds(args.pct, args.abs), args.top)
    target = args.out / args.folder.name
    write_pack(pack, target)
    print(render(pack))
    print(f"\nWrote {target / 'evidence.json'} and {target / 'flux_table.csv'}")


if __name__ == "__main__":
    main()
