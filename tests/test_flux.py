"""Milestone 2: loader validation, flux screen, variance bridge, evidence pack."""
from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from core.bridge import build_bridge
from core.evidence import evidence_pack, render, write_pack
from core.flux import FluxRow, Thresholds, is_breach, screen
from core.formatting import indian_group, inr, inr_short, pct
from core.loader import CloseData, GLLine, InputError, load_close
from datagen.generate import generate, write

SEEDS = range(10)
DIFFICULTIES = ("easy", "medium", "hard")


# --- fixtures ---------------------------------------------------------------
@pytest.fixture(scope="session")
def folders(tmp_path_factory: pytest.TempPathFactory) -> dict[tuple[int, str], Path]:
    root = tmp_path_factory.mktemp("close")
    return {(s, d): write(generate(s, d), root) for s in SEEDS for d in DIFFICULTIES}


def _line(je: str, period: str, account: str, net: int, cp: str = "", source: str = "AP") -> GLLine:
    y, m = map(int, period.split("-"))
    return GLLine(je, f"{je}-L1", date(y, m, 5), period, source, account, "", max(net, 0), max(-net, 0), cp,
                  "", None, "")


def _data(lines: list[GLLine]) -> CloseData:
    return CloseData("2026-10", "2026-11", (), (), tuple(lines), ())


def _rewrite(path: Path, mutate) -> None:
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    fields = list(rows[0])
    rows, fields = mutate(rows, fields)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


# --- formatting -------------------------------------------------------------
@pytest.mark.unit
@pytest.mark.parametrize("n,expected", [(0, "0"), (999, "999"), (1_000, "1,000"), (123_456, "1,23,456"),
                                        (1_234_567, "12,34,567"), (123_456_789, "12,34,56,789"),
                                        (-420_000, "-4,20,000")])
def test_indian_grouping(n: int, expected: str) -> None:
    assert indian_group(n) == expected


@pytest.mark.unit
def test_inr_variants() -> None:
    assert inr(-50_000) == "-₹50,000"
    assert inr_short(420_000) == "₹4.20L"
    assert inr_short(-15_000_000) == "-₹1.50 Cr"
    assert inr_short(55_000) == "₹55.0K"
    assert inr_short(900) == "₹900"
    assert pct(None) == "new" and pct(0.32) == "+32.0%"


# --- screen -----------------------------------------------------------------
@pytest.mark.unit
@pytest.mark.parametrize("prev,curr,flag", [
    (500_000, 550_000, True),     # exactly 10% and exactly 50K
    (500_000, 549_999, False),    # just under the absolute threshold
    (600_000, 655_000, False),    # 55K but only 9.2%
    (0, 60_000, True),            # new balance: pct not applicable
    (0, 40_000, False),           # new but small
    (-300_000, 100_000, True),    # sign flip
    (100_000, 0, True),           # cleared
])
def test_breach_rule(prev: int, curr: int, flag: bool) -> None:
    assert is_breach(prev, curr, Thresholds()) is flag


@pytest.mark.unit
def test_reasons() -> None:
    def row(p: int, c: int) -> FluxRow:
        return FluxRow("X", "X", "PL", p, c, is_breach(p, c, Thresholds()))
    assert row(0, 80_000).reason == "new balance"
    assert row(80_000, 0).reason == "balance cleared"
    assert row(-200_000, 200_000).reason == "sign flip"
    assert row(-200_000, -300_000).reason == "increase"
    assert row(500_000, 300_000).reason == "decrease"
    assert row(500_000, 510_000).reason == "within thresholds"


@pytest.mark.unit
@pytest.mark.parametrize("pct_t,abs_t", [(-0.1, 50_000), (0.1, -1), (15, 0)])
def test_bad_thresholds_rejected(pct_t: float, abs_t: int) -> None:
    with pytest.raises(ValueError):
        Thresholds(pct_t, abs_t)


# --- bridge -----------------------------------------------------------------
@pytest.mark.unit
def test_bridge_pl_counts_documents_and_reconciles() -> None:
    lines = [_line("J1", "2026-10", "6100", 420_000, "Landlord"),
             _line("J2", "2026-11", "6100", 420_000, "Landlord"),
             _line("J3", "2026-11", "6100", 420_000, "Landlord"),
             _line("J4", "2026-10", "6100", 50_000, "Old vendor")]
    b = build_bridge(_data(lines), FluxRow("6100", "Rent", "PL", 470_000, 840_000, True))
    landlord = next(d for d in b.drivers if d.key == "Landlord")
    assert (landlord.delta, landlord.prev_docs, landlord.curr_docs, landlord.kind) == (420_000, 1, 2, "changed")
    assert next(d for d in b.drivers if d.key == "Old vendor").kind == "absent"
    assert b.residual == 0


@pytest.mark.unit
def test_bridge_netting_journal_is_changed_not_new() -> None:
    lines = [_line("A", "2026-10", "6500", 250_000, source="JOURNAL"),
             _line("R", "2026-10", "6500", -250_000, source="JOURNAL"),
             _line("B", "2026-11", "6500", 250_000, source="JOURNAL")]
    b = build_bridge(_data(lines), FluxRow("6500", "Fees", "PL", 0, 250_000, True))
    (d,) = b.drivers
    assert (d.key, d.kind, d.prev_docs, d.curr_docs, d.delta) == ("(journal)", "changed", 2, 1, 250_000)


@pytest.mark.unit
def test_bridge_bs_uses_current_movement_and_rolls_up() -> None:
    lines = [_line(f"N{i}", "2026-11", "2000", -10_000 * (i + 1), f"V{i}") for i in range(5)]
    lines.append(_line("O1", "2026-10", "2000", -99_000, "V9"))  # last month only: not a driver
    b = build_bridge(_data(lines), FluxRow("2000", "AP", "BS", -500_000, -650_000, True), top=2)
    assert [d.key for d in b.drivers] == ["V4", "V3", "(other - 3 counterparties)"]
    assert b.residual == 0 and all(d.kind in ("movement", "other") for d in b.drivers)


# --- loader -----------------------------------------------------------------
@pytest.mark.unit
def test_loader_accepts_generated_folder(folders: dict) -> None:
    data = load_close(folders[(0, "easy")])
    assert (data.prev_period, data.curr_period) == ("2026-10", "2026-11")
    assert len(data.tb_curr) == 60 and data.gl


@pytest.mark.unit
@pytest.mark.parametrize("file,mutate,message", [
    ("gl.csv", lambda r, f: ([{k: v for k, v in x.items() if k != "narration"} for x in r],
                             [c for c in f if c != "narration"]), "missing columns"),
    ("gl.csv", lambda r, f: ([{**r[0], "debit": str(int(r[0]["debit"] or 0) + 1)}] + r[1:], f), "does not balance"),
    ("gl.csv", lambda r, f: ([{**r[0], "debit": "12.5"}] + r[1:], f), "whole-rupee"),
    ("tb_curr.csv", lambda r, f: ([{**r[0], "closing_balance": "1"}] + r[1:], f), "!= closing"),
    ("tb_prev.csv", lambda r, f: ([{**r[0], "period_debit": str(int(r[0]["period_debit"]) + 10),
                                    "closing_balance": str(int(r[0]["closing_balance"]) + 10)}] + r[1:], f),
     "does not match TB"),
])
def test_loader_rejects_bad_input(tmp_path: Path, file: str, mutate, message: str) -> None:
    folder = write(generate(1, "easy"), tmp_path)
    _rewrite(folder / file, mutate)
    with pytest.raises(InputError, match=message):
        load_close(folder)


@pytest.mark.unit
def test_loader_reports_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="file not found"):
        load_close(tmp_path)


# --- integration: recall against an independent calculation ------------------
def _independent_flags(folder: Path, pct_t: float = 0.10, abs_t: int = 50_000) -> set[str]:
    """Recompute the screen straight from the CSVs with pandas, sharing no code with core/."""
    gl = pd.read_csv(folder / "gl.csv", dtype={"account_code": str})
    tb_prev = pd.read_csv(folder / "tb_prev.csv", dtype={"account_code": str}).set_index("account_code")
    gl["net"] = gl["debit"] - gl["credit"]
    act = gl.pivot_table(index="account_code", columns="period", values="net", aggfunc="sum").fillna(0)
    act = act.reindex(tb_prev.index).fillna(0)
    prev_p, curr_p = sorted(act.columns)
    is_pl = tb_prev["statement"] == "PL"
    prev = act[prev_p].where(is_pl, tb_prev["closing_balance"])
    curr = act[curr_p].where(is_pl, tb_prev["closing_balance"] + act[curr_p])
    delta = (curr - prev).abs()
    flagged = (delta >= abs_t) & ((prev == 0) | (delta >= pct_t * prev.abs()))
    return set(flagged[flagged].index)


@pytest.mark.integration
@pytest.mark.parametrize("difficulty", DIFFICULTIES)
@pytest.mark.parametrize("seed", SEEDS)
def test_screen_recall_and_precision_are_exact(folders: dict, seed: int, difficulty: str) -> None:
    folder = folders[(seed, difficulty)]
    pack = evidence_pack(load_close(folder))
    ours = {f["account_code"] for f in pack["flagged"]}
    assert ours == _independent_flags(folder)
    key = json.loads((folder / "_answers" / "answer_key.json").read_text(encoding="utf-8"))
    assert ours == {f["account_code"] for f in key["flux_flags"]}


@pytest.mark.integration
@pytest.mark.parametrize("pct_t,abs_t", [(0.05, 25_000), (0.25, 100_000), (0.0, 0)])
def test_custom_thresholds_match_independent_calc(folders: dict, pct_t: float, abs_t: int) -> None:
    folder = folders[(2, "medium")]
    pack = evidence_pack(load_close(folder), Thresholds(pct_t, abs_t))
    assert {f["account_code"] for f in pack["flagged"]} == _independent_flags(folder, pct_t, abs_t)


@pytest.mark.integration
@pytest.mark.parametrize("difficulty", DIFFICULTIES)
@pytest.mark.parametrize("seed", SEEDS)
def test_every_bridge_reconciles(folders: dict, seed: int, difficulty: str) -> None:
    data = load_close(folders[(seed, difficulty)])
    for row in screen(data.tb_prev, data.tb_curr):  # all 60 accounts, flagged or not
        assert build_bridge(data, row).residual == 0, row.code


@pytest.mark.integration
@pytest.mark.parametrize("difficulty", DIFFICULTIES)
@pytest.mark.parametrize("seed", SEEDS)
def test_every_in_scope_error_is_traceable_from_a_bridge(folders: dict, seed: int, difficulty: str) -> None:
    """Each in-scope planted error's journal shows up in a driver of one of its flagged accounts."""
    folder = folders[(seed, difficulty)]
    pack = evidence_pack(load_close(folder), top=10_000)
    ids_by_account = {f["account_code"]: {j for d in f["bridge"]["drivers"]
                                          for j in d["curr_je_ids"] + d["prev_je_ids"]} for f in pack["flagged"]}
    key = json.loads((folder / "_answers" / "answer_key.json").read_text(encoding="utf-8"))
    for err in (e for e in key["errors"] if e["in_flux_scope"]):
        reachable = set().union(*(ids_by_account.get(a, set()) for a in err["accounts"]))
        assert set(err["je_ids"]) & reachable, err["error_id"]


@pytest.mark.integration
def test_evidence_pack_writes_and_renders(folders: dict, tmp_path: Path) -> None:
    pack = evidence_pack(load_close(folders[(0, "medium")]))
    write_pack(pack, tmp_path)
    saved = json.loads((tmp_path / "evidence.json").read_text(encoding="utf-8"))
    assert saved["meta"]["flagged"] == len(saved["flagged"]) > 0
    assert all(f["bridge"]["residual"] == 0 for f in saved["flagged"])
    with (tmp_path / "flux_table.csv").open(encoding="utf-8") as f:
        assert sum(1 for _ in csv.DictReader(f)) == 60
    assert "6100 Rent" in render(pack)
