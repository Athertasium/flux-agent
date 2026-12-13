"""Milestone 5: correcting entries are validated by code and posted to a pro-forma trial balance."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from baselines import rules
from core.findings import CloseReport, EntryLine, Finding, net_of
from core.flux import Thresholds
from core.loader import CloseData, load_close
from corrections.proforma import before_after, proforma_tb, to_markdown
from corrections.validate import check_entry, check_report, valid_findings
from datagen.generate import generate, write
from detectors import run_all
from detectors.index import Index, build_index
from evaluation.metrics import summarise
from evaluation.score import score


@pytest.fixture(scope="module")
def close(tmp_path_factory: pytest.TempPathFactory) -> tuple[CloseData, Index, dict, CloseReport]:
    folder = write(generate(42, "medium"), tmp_path_factory.mktemp("m5"))
    data = load_close(folder)
    key = json.loads((folder / "_answers" / "answer_key.json").read_text(encoding="utf-8"))
    return data, build_index(data), key, rules.investigate(data)


def _one(ix: Index) -> Finding:
    return next(f for f in run_all(ix) if f.type == "duplicate")


@pytest.mark.integration
def test_every_rules_fix_passes_validation(close: tuple) -> None:
    data, ix, _, report = close
    checks = check_report(ix, report)
    assert checks and all(c.ok for c in checks), [c for c in checks if not c.ok]


@pytest.mark.unit
def test_entry_to_unknown_account_is_rejected(close: tuple) -> None:
    ix = close[1]
    f = _one(ix)
    bad = replace(f, proposed_entry=(EntryLine("9999", debit=f.amount), EntryLine(f.accounts[0], credit=f.amount)))
    assert any("9999" in p for p in check_entry(ix, bad).problems)


@pytest.mark.unit
def test_amount_not_on_the_cited_journal_is_rejected(close: tuple) -> None:
    ix = close[1]
    f = _one(ix)
    a, other = f.accounts[0], next(ln.account for ln in f.proposed_entry if ln.account != f.accounts[0])
    bad = replace(f, amount=f.amount + 1, proposed_entry=(EntryLine(other, debit=f.amount + 1),
                                                          EntryLine(a, credit=f.amount + 1)))
    assert any("amount" in p for p in check_entry(ix, bad).problems)


@pytest.mark.unit
def test_unknown_journal_is_rejected(close: tuple) -> None:
    ix = close[1]
    assert any("JE-NOPE" in p for p in check_entry(ix, replace(_one(ix), je_ids=("JE-NOPE",))).problems)


@pytest.mark.unit
def test_fix_on_a_business_change_account_is_rejected(close: tuple) -> None:
    ix = close[1]
    f = _one(ix)
    labels = {f.accounts[0]: "business_change"}
    assert any("business_change" in p for p in check_entry(ix, f, labels).problems)


@pytest.mark.unit
def test_journal_corrected_twice_is_rejected(close: tuple) -> None:
    ix, report = close[1], close[3]
    f = report.findings[0]
    twice = replace(report, findings=(f, replace(f, confidence=0.1)))
    checks = check_report(ix, twice)
    assert not checks[1].ok and any("already" in p for p in checks[1].problems)
    assert valid_findings(ix, twice) == (f,)


@pytest.mark.integration
def test_proforma_tb_posts_fixes_without_touching_the_input(close: tuple) -> None:
    data, _, _, report = close
    before = data.tb_curr
    after = proforma_tb(data.tb_curr, report.findings)
    assert data.tb_curr is before and sum(r.closing for r in after) == sum(r.closing for r in before) == 0
    moved = {r.code for r, b in zip(after, before) if r.closing != b.closing}
    assert moved == set(net_of(ln for f in report.findings for ln in f.proposed_entry))


@pytest.mark.integration
def test_booking_error_accounts_are_no_longer_flagged_after_fixes(close: tuple) -> None:
    data, _, _, report = close
    rows = {m.code: m for m in before_after(data, report.findings, Thresholds())}
    for a in report.assessments:
        assert rows[a.account].flagged_before
        assert rows[a.account].flagged_after == (a.label != "booking_error"), a
    assert "| Account |" in to_markdown(tuple(rows.values()))


def _key_findings(key: dict) -> tuple[Finding, ...]:
    out = []
    for e in key["errors"]:
        if e["in_flux_scope"]:
            entry = tuple(EntryLine(r["account_code"], r["debit"], r["credit"]) for r in e["correct_entry"])
            out.append(Finding(e["type"], tuple(e["je_ids"]), tuple(e["accounts"]), e["amount"], 0.9, "", entry, "t"))
    return tuple(out)


@pytest.mark.unit
def test_misstatement_removed_by_perfect_and_by_no_fixes(close: tuple) -> None:
    key, report = close[2], close[3]
    perfect = replace(report, findings=_key_findings(key))
    nothing = replace(report, findings=())
    assert summarise([score(perfect, key)])["misstatement_removed"] == 1.0
    assert summarise([score(nothing, key)])["misstatement_removed"] == 0.0
    assert summarise([score(nothing, key, entries_invalid=2)])["entries_valid"] is None
    some = score(report, key, entries_invalid=1)
    assert summarise([some])["entries_valid"] == round(1 - 1 / len(report.findings), 4)

