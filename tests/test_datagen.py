"""Milestone 1: the synthetic close dataset is valid, reproducible and its answer key is right."""
from __future__ import annotations

import csv
import json
from functools import lru_cache

import pytest

from core.flux import screen
from core.tb import apply_entry
from datagen.trial_balance import build_tb
from datagen import coa
from datagen.errors_a import PLANS, _transpositions
from datagen.generate import Dataset, generate, write
from datagen.ledger import CURR, PREV, cr, correcting_lines, dr

SEEDS = range(15)
DIFFICULTIES = ("easy", "medium", "hard")


@lru_cache(maxsize=None)
def ds(seed: int, difficulty: str) -> Dataset:
    return generate(seed, difficulty)


# --- unit -------------------------------------------------------------------
@pytest.mark.unit
def test_correcting_lines_is_right_minus_wrong() -> None:
    wrong = (dr(coa.OFFICE_SUPPLIES, 100), cr(coa.AP, 100))
    right = (dr(coa.COMPUTERS, 100), cr(coa.AP, 100))
    assert correcting_lines(wrong, right) == (dr(coa.COMPUTERS, 100), cr(coa.OFFICE_SUPPLIES, 100))


@pytest.mark.unit
def test_transpositions_swap_adjacent_digits_only() -> None:
    assert 132_000 in _transpositions(123_000)
    assert all(abs(t - 123_000) >= 9_000 for t in _transpositions(123_000))
    assert _transpositions(111_111) == []


@pytest.mark.unit
def test_flux_requires_both_thresholds() -> None:
    d = ds(0, "easy")
    rows = {r.code: r for r in screen(d.tb_prev, d.tb_curr)}
    for r in rows.values():
        big_abs = abs(r.delta) >= 50_000
        big_pct = r.prev == 0 or abs(r.delta) / abs(r.prev) >= 0.10
        assert r.flagged == (big_abs and big_pct), r.code


@pytest.mark.unit
def test_unknown_difficulty_rejected() -> None:
    with pytest.raises(ValueError):
        generate(0, "extreme")


# --- integration ------------------------------------------------------------
@pytest.mark.integration
@pytest.mark.parametrize("difficulty", DIFFICULTIES)
@pytest.mark.parametrize("seed", SEEDS)
def test_generates_and_passes_integrity(seed: int, difficulty: str) -> None:
    d = ds(seed, difficulty)  # generate() runs check_dataset and raises on any failure
    assert len(d.errors) == len(PLANS[difficulty])


@pytest.mark.integration
def test_same_seed_is_reproducible() -> None:
    a, b = generate(7, "medium"), generate(7, "medium")
    assert a.gl_rows() == b.gl_rows()
    assert a.answer_key == b.answer_key


@pytest.mark.integration
def test_different_seeds_differ() -> None:
    assert ds(1, "medium").gl_rows() != ds(2, "medium").gl_rows()


@pytest.mark.integration
@pytest.mark.parametrize("difficulty", DIFFICULTIES)
@pytest.mark.parametrize("seed", SEEDS)
def test_corrections_restore_clean_pnl(seed: int, difficulty: str) -> None:
    """Posting every correcting entry gives back exactly the error-free P&L for November."""
    d = ds(seed, difficulty)
    clean = {r.code: r.activity for r in build_tb(d.clean_ledger, *CURR) if r.statement == "PL"}
    corrected = {r.code: r.activity for r in d.tb_curr_corrected if r.statement == "PL"}
    assert corrected == clean


@pytest.mark.integration
@pytest.mark.parametrize("seed", SEEDS)
def test_october_is_untouched_by_errors(seed: int) -> None:
    d = ds(seed, "hard")
    assert build_tb(d.clean_ledger, *PREV) == d.tb_prev


@pytest.mark.integration
@pytest.mark.parametrize("seed", SEEDS)
def test_headline_errors_are_in_flux_scope(seed: int) -> None:
    """Rent booked early, capex expensed and the unreversed accrual are big enough to always flag."""
    errors = {e["type"]: e for e in ds(seed, "easy").answer_key["errors"]}
    for kind in ("wrong_period", "misclassification", "accrual_not_reversed"):
        assert errors[kind]["in_flux_scope"], kind


@pytest.mark.integration
@pytest.mark.parametrize("seed", SEEDS)
def test_gl_volume_is_realistic(seed: int) -> None:
    per_period = ds(seed, "medium").answer_key["summary"]["gl_lines_per_period"]
    assert set(per_period) == {"2026-10", "2026-11"}
    assert all(1_000 <= n <= 5_000 for n in per_period.values())


@pytest.mark.integration
def test_answer_key_does_not_leak_into_agent_inputs(tmp_path) -> None:
    folder = write(ds(3, "hard"), tmp_path)
    with (folder / "gl.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert "tags" not in rows[0] and "key" not in rows[0]
    text = " ".join(r["narration"].lower() for r in rows)
    for word in ("duplicate", "error", "wrong period", "misclass", "transpos"):
        assert word not in text
    assert {p.name for p in folder.iterdir()} == {"gl.csv", "tb_prev.csv", "tb_curr.csv", "vendors.csv", "_answers"}
    key = json.loads((folder / "_answers" / "answer_key.json").read_text(encoding="utf-8"))
    assert key["meta"]["seed"] == 3


@pytest.mark.integration
def test_corrected_tb_matches_applying_answer_key(tmp_path) -> None:
    d = ds(4, "medium")
    tb = d.tb_curr
    for err in d.answer_key["errors"]:
        tb = apply_entry(tb, [dr(x["account_code"], x["debit"]) if x["debit"] else cr(x["account_code"], x["credit"])
                              for x in err["correct_entry"]])
    assert tb == d.tb_curr_corrected
