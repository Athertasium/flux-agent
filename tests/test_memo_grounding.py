"""Milestone 6: every number the model writes must match a number code computed."""
from __future__ import annotations

import pytest

from memo.grounding import Facts, extract_numbers, strip_ungrounded, ungrounded

FACTS = Facts(amounts=frozenset({420_000, 123_456, 12_000_000, 55_000, 2_140}),
              percents=frozenset({22.36, 100.0}), integers=frozenset({6100, 3, 25, 2026}))


@pytest.mark.unit
@pytest.mark.parametrize(("text", "kind", "value"), [
    ("₹1,23,456", "inr", 123_456), ("Rs. 4.2L", "inr", 420_000), ("₹1.2 Cr", "inr", 12_000_000),
    ("4.2 lakh", "inr", 420_000), ("₹55.0K", "inr", 55_000), ("-₹2,140", "inr", 2_140),
    ("INR 1,20,00,000", "inr", 12_000_000), ("22.4%", "pct", 22.4), ("+100%", "pct", 100.0),
    ("25 accounts", "int", 25), ("1.2 crore", "inr", 12_000_000)])
def test_extracts_indian_formats(text: str, kind: str, value: float) -> None:
    (m,) = extract_numbers(text)
    assert (m.kind, m.value) == (kind, value)


@pytest.mark.unit
def test_journal_ids_and_periods_are_not_numbers() -> None:
    assert extract_numbers("JE-004199 was posted in 2026-11 to account 6100.") == \
        extract_numbers("account 6100")


@pytest.mark.unit
@pytest.mark.parametrize("text", ["Rent rose ₹4.2L (22.4%) on account 6100.", "₹1,23,456 duplicate",
                                  "₹1.2 Cr revenue in 2026", "3 errors across 25 accounts", "a 100% increase",
                                  "₹55K"])
def test_grounded_text_passes(text: str) -> None:
    assert ungrounded(text, FACTS) == ()


@pytest.mark.unit
@pytest.mark.parametrize(("text", "bad"), [("Rent rose ₹4.5L", "₹4.5L"), ("₹1,23,457 duplicate", "₹1,23,457"),
                                           ("up 23%", "23%"), ("7 errors", "7"), ("₹1.3 Cr", "₹1.3 Cr")])
def test_ungrounded_numbers_are_caught(text: str, bad: str) -> None:
    assert [m.raw for m in ungrounded(text, FACTS)] == [bad]


@pytest.mark.unit
def test_rounding_tolerance_follows_stated_precision() -> None:
    near = Facts(amounts=frozenset({416_000}), percents=frozenset(), integers=frozenset())
    assert ungrounded("₹4.2L", near) == ()  # 4.16L rounds to 4.2L
    assert ungrounded("₹4.20L", near) != ()  # two decimals claim more precision than the fact has


@pytest.mark.unit
def test_strip_keeps_only_grounded_sentences() -> None:
    text = "Rent doubled to ₹4.2L. Marketing rose ₹9.9L. Three items need review."
    assert strip_ungrounded(text, FACTS) == "Rent doubled to ₹4.2L. Three items need review."
