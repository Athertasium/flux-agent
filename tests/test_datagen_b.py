"""Milestone 7: generator B, the held-out test set, is valid and does not look like generator A."""
from __future__ import annotations

import csv
from functools import lru_cache

import pytest

from datagen.brand_b import VENDORS_B, doc_b
from datagen.errors_b import PLANS, _far_swaps
from datagen.generate import Dataset, generate, write
from datagen.ledger import CURR, PREV
from datagen.profiles import VENDORS
from datagen.trial_balance import build_tb

SEEDS = range(10)
DIFFICULTIES = ("easy", "medium", "hard")


@lru_cache(maxsize=None)
def ds(seed: int, difficulty: str) -> Dataset:
    return generate(seed, difficulty, "B")


@pytest.mark.unit
def test_far_swaps_skip_a_digit_and_are_material() -> None:
    assert _far_swaps(123_500) == [321_500]  # 1st and 3rd digits; 1,53,200 is too small a change to count
    assert _far_swaps(111_111) == []


@pytest.mark.unit
def test_doc_numbers_take_the_b_format() -> None:
    assert doc_b("PPL/26-27/0001") == "LRH-00001" and doc_b("JV/26-27/0123") == "JNL-00123"
    assert doc_b("OB/26-27") == "OPN-FY27" and doc_b("free text") == "free text"


@pytest.mark.unit
def test_unknown_generator_rejected() -> None:
    with pytest.raises(ValueError):
        generate(0, "easy", "C")


@pytest.mark.integration
@pytest.mark.parametrize("difficulty", DIFFICULTIES)
@pytest.mark.parametrize("seed", SEEDS)
def test_b_generates_passes_integrity_and_restores_clean_pnl(seed: int, difficulty: str) -> None:
    d = ds(seed, difficulty)  # generate() runs check_dataset
    assert len(d.errors) == len(PLANS[difficulty]) and d.answer_key["meta"]["generator"] == "B"
    clean = {r.code: r.activity for r in build_tb(d.clean_ledger, *CURR) if r.statement == "PL"}
    assert {r.code: r.activity for r in d.tb_curr_corrected if r.statement == "PL"} == clean
    assert build_tb(d.clean_ledger, *PREV) == d.tb_prev


@pytest.mark.integration
def test_b_is_reproducible_and_differs_from_a() -> None:
    assert generate(7, "medium", "B").gl_rows() == ds(7, "medium").gl_rows()
    assert generate(7, "medium").gl_rows() != ds(7, "medium").gl_rows()


@pytest.mark.integration
@pytest.mark.parametrize("difficulty", DIFFICULTIES)
def test_b_inputs_carry_none_of_a_names_or_document_format(tmp_path, difficulty: str) -> None:
    folder = write(ds(3, difficulty), tmp_path)
    assert folder.name == f"seed3_{difficulty}_B"
    text = (folder / "gl.csv").read_text(encoding="utf-8") + (folder / "vendors.csv").read_text(encoding="utf-8")
    for v in VENDORS:
        assert v.name not in text, v.name
    assert "/26-27" not in text and "CloudStack" not in text and "Orion" not in text
    with (folder / "vendors.csv").open(encoding="utf-8") as f:
        assert {r["vendor_name"] for r in csv.DictReader(f)} == {v.name for v in VENDORS_B}
    narrations = " ".join(r["narration"].lower() for r in csv.DictReader((folder / "gl.csv").open(encoding="utf-8")))
    for word in ("duplicate", "error", "wrong period", "misclass", "transpos"):
        assert word not in narrations


@pytest.mark.integration
def test_b_has_the_hard_cases() -> None:
    keys = [ds(s, "hard").answer_key for s in SEEDS]
    errors = [e for k in keys for e in k["errors"]]
    assert {e["type"] for e in errors} == {"duplicate", "wrong_period", "misclassification", "accrual_not_reversed",
                                           "transposition"}
    assert any(not e["in_flux_scope"] for e in errors)  # below threshold or offset
    assert sum(e["in_flux_scope"] for e in errors) / len(errors) >= 0.8
    assert any(f["expected_label"] == "mixed" for k in keys for f in k["flux_flags"])  # error + real change
    assert all("Nimbus" in " ".join(c["description"] for c in k["business_changes"]) for k in keys)
