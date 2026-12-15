"""flux-agent: one command from close files to workbook, memo and reviewer UI.

  flux-agent run data/seed42_medium                                    # rules, offline
  flux-agent run --prev tb_oct.csv --curr tb_nov.csv --gl gl.csv --vendors vendors.csv --name nov
  flux-agent run data/seed42_medium --method agent --memo              # model investigates and writes prose
  flux-agent run data/seed42_medium --report out/seed42_medium/report.json   # re-export, no model calls
  flux-agent review data/seed42_medium                                 # accept / reject entries in a browser

`run` writes out/<name>/: report.json, flux_workbook.xlsx and memo.md. When out/<name>/decisions.json exists
(the reviewer UI saves it), rejected entries stay out of the pro-forma TB, the workbook and the memo.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

from core.findings import CloseReport
from core.flux import PCT_THRESHOLD, ABS_THRESHOLD, Thresholds
from core.loader import CloseData, InputError, load_close, load_files
from core.report_io import load_report, save_report
from output.close_view import CloseView, build_view
from output.workbook import write_workbook
from review.decisions import load_decisions

TABLES_ONLY = ("Tables only: this memo was produced without a model. Run with --memo for the written commentary.",)
APP = Path(__file__).parent / "review" / "app.py"


@dataclass(frozen=True)
class RunResult:
    folder: Path
    view: CloseView
    files: tuple[Path, ...]


def _inputs(p: argparse.ArgumentParser) -> None:
    p.add_argument("folder", nargs="?", type=Path, help="close folder with gl/tb_prev/tb_curr/vendors .csv")
    p.add_argument("--prev", type=Path, help="previous trial balance (instead of a folder)")
    p.add_argument("--curr", type=Path, help="current trial balance")
    p.add_argument("--gl", type=Path, help="GL detail for both months")
    p.add_argument("--vendors", type=Path, help="vendor master")
    p.add_argument("--name", default="", help="output folder name (default: the input folder's name)")
    p.add_argument("--out", type=Path, default=Path("out"))


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="flux-agent", description="Month-end flux analysis.")
    sub = root.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="investigate a close; write report, workbook and memo")
    _inputs(run)
    run.add_argument("--method", choices=("rules", "llm-only", "agent"), default="rules",
                     help="llm-only: whole close in one prompt, no tools (a baseline, not the product)")
    run.add_argument("--report", type=Path, help="reuse a saved report.json instead of investigating")
    run.add_argument("--memo", action="store_true", help="have the model write the memo's prose")
    run.add_argument("--provider", choices=("nvidia", "anthropic"), default="nvidia")
    run.add_argument("--model", default="")
    run.add_argument("--pct", type=float, default=PCT_THRESHOLD)
    run.add_argument("--abs", type=int, default=ABS_THRESHOLD)
    review = sub.add_parser("review", help="open the reviewer UI for a close already run")
    _inputs(review)
    return root


def load_inputs(args: argparse.Namespace) -> tuple[CloseData, str]:
    files = (args.prev, args.curr, args.gl, args.vendors)
    if args.folder and any(files):
        raise SystemExit("give either a folder or --prev/--curr/--gl/--vendors, not both")
    if args.folder:
        return load_close(args.folder), args.name or args.folder.resolve().name
    if not all(files):
        raise SystemExit("without a folder, all of --prev, --curr, --gl and --vendors are needed")
    return load_files(*files), args.name or "close"


def _client(args: argparse.Namespace):  # noqa: ANN202 - provider client types live in agent/
    from agent.investigate import PROVIDERS
    make_client, default_model = PROVIDERS[args.provider]
    return make_client(), args.model or default_model


def investigate(args: argparse.Namespace, data: CloseData, t: Thresholds) -> CloseReport:
    if args.report:
        return load_report(args.report)
    if args.method == "rules":
        from baselines import rules
        return rules.investigate(data, t)
    client, model = _client(args)
    if args.method == "llm-only":
        from baselines import llm_only
        return llm_only.investigate(data, client=client, model=model, t=t)
    from agent.investigate import investigate as agent_investigate
    return agent_investigate(data, client=client, model=model, t=t)


def memo_text(args: argparse.Namespace, view: CloseView) -> str:
    """Rejected and invalid entries are left out, so the memo describes what the pro-forma TB shows."""
    from memo.assemble import MemoProse, render
    from memo.facts import build_inputs
    inputs = build_inputs(view.data, replace(view.report, findings=view.posted), view.t)
    if not args.memo:
        return render(inputs, MemoProse(headline=TABLES_ONLY))
    from memo.write import write_memo
    client, model = _client(args)
    return write_memo(client, model, inputs).markdown


def run(args: argparse.Namespace) -> RunResult:
    data, name = load_inputs(args)
    t = Thresholds(args.pct, args.abs)
    folder = args.out / name
    report = investigate(args, data, t)
    view = build_view(data, report, load_decisions(folder / "decisions.json"), t)
    save_report(report, folder / "report.json")
    workbook = write_workbook(view, folder / "flux_workbook.xlsx")
    memo = folder / "memo.md"
    memo.write_text(memo_text(args, view), encoding="utf-8")
    return RunResult(folder, view, (folder / "report.json", workbook, memo))


def summary(result: RunResult) -> str:
    v = result.view
    invalid = sum(not e.check.ok for e in v.entries)
    lines = [f"{v.report.method}: {sum(r.flagged for r in v.flux)} accounts flagged, {len(v.entries)} correcting "
             f"entries proposed ({invalid} invalid), {len(v.posted)} posted to the pro-forma TB."]
    lines += [f"  {e.ref} {e.finding.type:<21} {','.join(e.finding.je_ids):<22} {e.decision.status}"
              f"{'' if e.check.ok else '  INVALID: ' + '; '.join(e.check.problems)}" for e in v.entries]
    lines += [f"Wrote {p}" for p in result.files]
    return "\n".join(lines)


def review(args: argparse.Namespace) -> int:
    data_args = ["--folder", str(args.folder)] if args.folder else \
        ["--prev", str(args.prev), "--curr", str(args.curr), "--gl", str(args.gl), "--vendors", str(args.vendors)]
    _, name = load_inputs(args)  # fail here, with the loader's message, rather than inside the browser
    out = args.out / name
    if not (out / "report.json").is_file():
        raise SystemExit(f"{out / 'report.json'} not found: run `flux-agent run` first")
    cmd = [sys.executable, "-m", "streamlit", "run", str(APP), "--", *data_args, "--out-dir", str(out)]
    return subprocess.call(cmd)


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parser().parse_args(argv)
    try:
        if args.command == "review":
            return review(args)
        print(summary(run(args)))
        return 0
    except (InputError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
