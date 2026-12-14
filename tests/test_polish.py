"""Milestone 8: report JSON, review decisions, the close view, the Excel workbook, the CLI and the reviewer UI."""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from openpyxl import load_workbook

from baselines import rules
from cli import main as cli_main
from core.findings import CloseReport
from core.loader import CloseData, InputError, load_close, load_files
from core.report_io import load_report, report_from_dict, report_to_dict, save_report
from datagen.generate import generate, write
from memo.facts import build_inputs
from output.close_view import NOT_INVESTIGATED, build_view, complete
from output.workbook import build_workbook
from review.decisions import Decision, decide, key_of, load_decisions, posted_findings, save_decisions


@pytest.fixture(scope="module")
def close(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, CloseData, CloseReport]:
    folder = write(generate(42, "medium"), tmp_path_factory.mktemp("m8"))
    data = load_close(folder)
    return folder, data, rules.investigate(data)


# --- loader -------------------------------------------------------------------
@pytest.mark.integration
def test_load_files_matches_load_close(close: tuple) -> None:
    folder, data, _ = close
    again = load_files(folder / "tb_prev.csv", folder / "tb_curr.csv", folder / "gl.csv", folder / "vendors.csv")
    assert again == data


@pytest.mark.unit
def test_load_files_reports_a_missing_file(close: tuple, tmp_path: Path) -> None:
    folder = close[0]
    with pytest.raises(InputError, match="file not found"):
        load_files(folder / "tb_prev.csv", folder / "tb_curr.csv", tmp_path / "nope.csv", folder / "vendors.csv")


# --- report JSON ----------------------------------------------------------------
@pytest.mark.unit
def test_report_round_trips_through_json(close: tuple, tmp_path: Path) -> None:
    report = replace(close[2], usage=(("input_tokens", 10),), notes=("a note",))
    save_report(report, tmp_path / "r" / "report.json")
    assert load_report(tmp_path / "r" / "report.json") == report


@pytest.mark.unit
def test_malformed_report_is_rejected(close: tuple) -> None:
    d = report_to_dict(close[2])
    with pytest.raises(ValueError, match="not a close report"):
        report_from_dict({k: v for k, v in d.items() if k != "findings"})
    d["findings"][0]["proposed_entry"][0]["debit"] += 1  # unbalanced entry
    with pytest.raises(ValueError, match="does not balance"):
        report_from_dict(d)


# --- decisions ------------------------------------------------------------------
@pytest.mark.unit
def test_decide_returns_a_new_mapping(close: tuple) -> None:
    f = close[2].findings[0]
    before: dict[str, Decision] = {}
    after = decide(before, f, "rejected", "posted by payroll team")
    assert before == {} and after[key_of(f)] == Decision("rejected", "posted by payroll team")


@pytest.mark.unit
def test_unknown_status_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown review status"):
        Decision("maybe")


@pytest.mark.unit
def test_decisions_round_trip_and_missing_file_is_empty(close: tuple, tmp_path: Path) -> None:
    assert load_decisions(tmp_path / "none.json") == {}
    d = decide({}, close[2].findings[0], "accepted", "ok ✓")
    save_decisions(d, tmp_path / "decisions.json")
    assert load_decisions(tmp_path / "decisions.json") == d


@pytest.mark.unit
def test_malformed_decisions_file_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "decisions.json").write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="expected an object"):
        load_decisions(tmp_path / "decisions.json")


# --- close view -----------------------------------------------------------------
@pytest.mark.integration
def test_rejected_entry_is_not_posted(close: tuple) -> None:
    _, data, report = close
    f = report.findings[0]
    view = build_view(data, report, decide({}, f, "rejected"))
    assert f not in view.posted and len(view.posted) == len(report.findings) - 1
    assert posted_findings(report.findings, [e.check for e in view.entries], decide({}, f, "rejected")) == view.posted


@pytest.mark.integration
def test_invalid_entry_is_never_posted_even_if_accepted(close: tuple) -> None:
    _, data, report = close
    f = report.findings[0]
    bad = replace(f, je_ids=("JE-NOPE",))
    view = build_view(data, replace(report, findings=(bad,) + report.findings[1:]), decide({}, bad, "accepted"))
    assert not view.entries[0].check.ok and not view.entries[0].posted


@pytest.mark.integration
def test_proforma_balances_and_profit_impact_matches_memo(close: tuple) -> None:
    _, data, report = close
    view = build_view(data, report)
    assert sum(r.closing for r in view.proforma) == 0
    assert view.profit_impact == build_inputs(data, report).profit_impact != 0


@pytest.mark.integration
def test_partial_report_gets_rules_labels_with_a_note(close: tuple) -> None:
    _, data, report = close
    partial = replace(report, assessments=report.assessments[:1])
    view = build_view(data, partial)
    flagged = {r.code for r in view.flux if r.flagged}
    assert {a.account for a in view.report.assessments} == flagged
    assert all(a.note == NOT_INVESTIGATED for a in view.report.assessments[1:])
    assert view.report.notes and complete(report, view.flux, view.t) is report


# --- workbook -------------------------------------------------------------------
@pytest.mark.integration
def test_workbook_sheets_and_totals(close: tuple) -> None:
    _, data, report = close
    view = build_view(data, report, decide({}, report.findings[0], "rejected"))
    wb = build_workbook(view)
    assert wb.sheetnames == ["Summary", "Flux", "Drivers", "Proposed JEs", "Pro-forma TB"]
    assert wb["Flux"].max_row == len(data.tb_curr) + 1
    jes = list(wb["Proposed JEs"].iter_rows(min_row=2, values_only=True))
    assert len(jes) == sum(len(f.proposed_entry) for f in report.findings)
    assert sum(r[5] or 0 for r in jes) == sum(r[6] or 0 for r in jes)  # debits = credits
    assert {r[12] for r in jes if r[1] == ",".join(report.findings[0].je_ids)} == {""}  # rejected: not posted
    total = list(wb["Pro-forma TB"].iter_rows(values_only=True))[-1]
    assert total[1].startswith("Total") and total[3] == 0 and total[6] == 0 and total[4] == total[5]


@pytest.mark.integration
def test_workbook_values_are_numbers_not_text(close: tuple) -> None:
    _, data, report = close
    ws = build_workbook(build_view(data, report))["Flux"]
    prev = [c.value for c in ws["E"][1:]]
    assert all(isinstance(v, int) for v in prev)


# --- CLI ------------------------------------------------------------------------
@pytest.mark.integration
def test_cli_run_writes_report_workbook_and_memo(close: tuple, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    folder = close[0]
    assert cli_main(["run", str(folder), "--out", str(tmp_path)]) == 0
    out = tmp_path / folder.name
    assert {p.name for p in out.iterdir()} == {"report.json", "flux_workbook.xlsx", "memo.md"}
    assert load_report(out / "report.json") == close[2]
    assert "Tables only" in (out / "memo.md").read_text(encoding="utf-8")
    assert f"{len(close[2].findings)} correcting entries proposed" in capsys.readouterr().out


@pytest.mark.integration
def test_cli_honours_saved_decisions(close: tuple, tmp_path: Path) -> None:
    folder, _, report = close
    f = report.findings[0]
    save_decisions(decide({}, f, "rejected"), tmp_path / folder.name / "decisions.json")
    assert cli_main(["run", str(folder), "--out", str(tmp_path)]) == 0
    wb = load_workbook(tmp_path / folder.name / "flux_workbook.xlsx")
    rows = list(wb["Proposed JEs"].iter_rows(min_row=2, values_only=True))
    assert {(r[10], r[12]) for r in rows if r[1] == ",".join(f.je_ids)} == {("rejected", None)}  # empty cell reads back as None
    memo = (tmp_path / folder.name / "memo.md").read_text(encoding="utf-8")
    assert ",".join(f.je_ids) not in memo


@pytest.mark.integration
def test_cli_explicit_files_and_saved_report(close: tuple, tmp_path: Path) -> None:
    folder, _, report = close
    save_report(report, tmp_path / "saved.json")
    args = ["run", "--prev", str(folder / "tb_prev.csv"), "--curr", str(folder / "tb_curr.csv"), "--gl",
            str(folder / "gl.csv"), "--vendors", str(folder / "vendors.csv"), "--name", "nov",
            "--report", str(tmp_path / "saved.json"), "--out", str(tmp_path)]
    assert cli_main(args) == 0
    assert json.loads((tmp_path / "nov" / "report.json").read_text(encoding="utf-8"))["method"] == "rules"


@pytest.mark.unit
def test_cli_input_mistakes(close: tuple, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    folder = close[0]
    with pytest.raises(SystemExit, match="not both"):
        cli_main(["run", str(folder), "--gl", str(folder / "gl.csv")])
    with pytest.raises(SystemExit, match="all of --prev"):
        cli_main(["run", "--gl", str(folder / "gl.csv")])
    assert cli_main(["run", str(tmp_path), "--out", str(tmp_path)]) == 2
    assert "file not found" in capsys.readouterr().err
    assert cli_main(["run", str(folder), "--pct", "-1", "--out", str(tmp_path)]) == 2


@pytest.mark.unit
def test_review_needs_a_run_first(close: tuple, tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="run `flux-agent run` first"):
        cli_main(["review", str(close[0]), "--out", str(tmp_path)])


# --- reviewer UI ----------------------------------------------------------------
@pytest.mark.integration
def test_reviewer_app_renders_and_saves(close: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    testing = pytest.importorskip("streamlit.testing.v1")
    folder, _, report = close
    save_report(report, tmp_path / "report.json")
    monkeypatch.setattr(sys, "argv", ["app.py", "--folder", str(folder), "--out-dir", str(tmp_path)])
    at = testing.AppTest.from_file(str(Path(__file__).parents[1] / "review" / "app.py"), default_timeout=60).run()
    assert not at.exception, at.exception
    n = str(len(report.findings))
    assert [m.value for m in at.metric][1:3] == [n, n] and len(at.radio) == len(report.findings)
    at.radio[0].set_value("rejected").run()
    next(b for b in at.button if b.label == "Save decisions").click().run()
    assert load_decisions(tmp_path / "decisions.json")[key_of(report.findings[0])].status == "rejected"
