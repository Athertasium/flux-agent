"""Reviewer UI: the controller accepts or rejects each proposed correcting entry, then exports.

Started by `flux-agent review <folder>`; it reads out/<name>/report.json and saves decisions.json beside it.
Display only: every number shown comes from output.close_view, which code computed.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # streamlit runs this file as a script, not as part of the package
    sys.path.insert(0, str(ROOT))

from core.formatting import inr, pct  # noqa: E402
from core.loader import CloseData, load_close, load_files  # noqa: E402
from core.report_io import load_report  # noqa: E402
from memo.assemble import MemoProse, render  # noqa: E402
from memo.facts import build_inputs  # noqa: E402
from output.close_view import CloseView, ProposedEntry, build_view  # noqa: E402
from output.workbook import write_workbook  # noqa: E402
from review.decisions import STATUSES, Decision, load_decisions, save_decisions  # noqa: E402


def _args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path)
    for name in ("prev", "curr", "gl", "vendors"):
        p.add_argument(f"--{name}", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    return p.parse_args(sys.argv[1:])


@st.cache_resource
def _data(folder: Path | None, files: tuple[Path | None, ...]) -> CloseData:
    return load_close(folder) if folder else load_files(*files)


def _entry_card(e: ProposedEntry, names: dict[str, str]) -> Decision:
    f = e.finding
    head = f"{e.ref} · {f.type.replace('_', ' ')} · {', '.join(f.je_ids)} · {inr(f.amount)}"
    with st.expander(("✅ " if e.posted else "⛔ ") + head, expanded=e.decision.status == "pending"):
        st.write(f.evidence)
        lines = pd.DataFrame([{"Account": f"{ln.account} {names.get(ln.account, '')}", "Debit": inr(ln.debit)
                               if ln.debit else "", "Credit": inr(ln.credit) if ln.credit else ""}
                              for ln in f.proposed_entry])
        st.table(lines)
        st.caption(f"Confidence {f.confidence:.2f} · detector {f.detector or '-'}")
        if not e.check.ok:
            st.error("Code rejected this entry; it cannot be posted: " + "; ".join(e.check.problems))
        status = st.radio("Decision", STATUSES, index=STATUSES.index(e.decision.status), key=f"s-{e.ref}",
                          horizontal=True, disabled=not e.check.ok)
        note = st.text_input("Note", e.decision.note, key=f"n-{e.ref}")
    return Decision(status, note)


def _flux_table(v: CloseView) -> pd.DataFrame:
    labels = v.labels
    rows = [{"Account": f"{r.code} {r.name}", "Previous": inr(r.prev), "Current": inr(r.curr),
             "Change": inr(r.delta), "%": pct(r.pct), "Label": labels[r.code].label if r.code in labels else "",
             "Change after": inr(v.movements[r.code].delta_after),
             "Still flagged": "yes" if v.movements[r.code].flagged_after else ""}
            for r in v.flux if r.flagged]
    return pd.DataFrame(rows)


def _drivers(v: CloseView) -> None:
    labels = v.labels
    for b in v.bridges:
        a = labels.get(b.code)
        with st.expander(f"{b.code} {b.name} · {inr(b.delta)} · {a.label if a else ''}"):
            if a and a.note:
                st.write(a.note)
            st.table(pd.DataFrame([{"Driver": d.key, "Kind": d.kind, "Previous": inr(d.prev), "Current": inr(d.curr),
                                    "Contribution": inr(d.delta), "Docs": f"{d.prev_docs}→{d.curr_docs}"}
                                   for d in b.drivers]))


def _export(v: CloseView, out: Path) -> None:
    path = write_workbook(v, out / "flux_workbook.xlsx")
    inputs = build_inputs(v.data, replace(v.report, findings=v.posted), v.t)
    (out / "memo.md").write_text(render(inputs, MemoProse(headline=("Tables only, exported from the reviewer.",))),
                                 encoding="utf-8")
    st.success(f"Wrote {path} and {out / 'memo.md'}")
    st.download_button("Download workbook", path.read_bytes(), file_name=path.name)


def main() -> None:
    args = _args()
    st.set_page_config(page_title="Flux review", layout="wide")
    data = _data(args.folder, (args.prev, args.curr, args.gl, args.vendors))
    report = load_report(args.out_dir / "report.json")
    decisions = load_decisions(args.out_dir / "decisions.json")
    view = build_view(data, report, decisions)
    st.title(f"Flux review · {data.curr_period} vs {data.prev_period}")
    st.caption(f"Investigated by {report.method}. Entries are posted when code found them valid and you have "
               "not rejected them.")
    cols = st.columns(4)
    cols[0].metric("Accounts flagged", sum(r.flagged for r in view.flux))
    cols[1].metric("Entries proposed", len(view.entries))
    cols[2].metric("Posted", len(view.posted))
    cols[3].metric("Profit impact", inr(view.profit_impact))
    entries, flux, drivers = st.tabs(["Proposed entries", "Flagged accounts", "Drivers"])
    with entries:
        names = view.names
        new = {",".join(e.finding.je_ids): _entry_card(e, names) for e in view.entries}
        if st.button("Save decisions", type="primary"):
            save_decisions(new, args.out_dir / "decisions.json")
            st.rerun()
        if st.button("Save and export workbook and memo"):
            save_decisions(new, args.out_dir / "decisions.json")
            _export(build_view(data, report, new), args.out_dir)
    with flux:
        st.dataframe(_flux_table(view), hide_index=True, width="stretch")
    with drivers:
        _drivers(view)


main()
