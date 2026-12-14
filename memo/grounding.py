"""Grounding check for model-written memo text (milestone 6).

Every number in the text is extracted (₹1,23,456 / ₹4.2L / ₹1.2 Cr / 4.2 lakh / 22.4% / plain counts) and must
match a number code computed. A rounded figure matches when the fact rounds to it at the precision written:
₹4.2L stands for anything from ₹4.15L to ₹4.25L, ₹1,23,456 only for itself. Journal ids and periods are not
numbers. Signs are ignored, since the text says "fell" or "rose".
"""
from __future__ import annotations

import re
from dataclasses import dataclass

UNITS = {"cr": 10_000_000, "crore": 10_000_000, "crores": 10_000_000, "l": 100_000, "lakh": 100_000,
         "lakhs": 100_000, "lac": 100_000, "lacs": 100_000, "k": 1_000}
_NUM = r"\d[\d,]*(?:\.\d+)?"
MONEY = re.compile(rf"[-−]?(?:(?:₹|\bRs\.?|\bINR)\s*(?P<a>{_NUM})(?:\s*(?P<ua>crores?|cr\b|lakhs?|lacs?|l\b|k\b))?"
                   rf"|\b(?P<b>{_NUM})\s*(?P<ub>crores?|cr\b|lakhs?|lacs?)\b)", re.IGNORECASE)
PERCENT = re.compile(rf"[+-]?(?P<n>{_NUM})\s*(?:%|percent\b)", re.IGNORECASE)
PLAIN = re.compile(rf"(?<![\w.,]){_NUM}(?![\w%])")
NOT_NUMBERS = re.compile(r"\bJE-\d+\b|\b\d{4}-\d{2}(?:-\d{2})?\b")
SENTENCE_END = re.compile(r"(?<=[.!?])(?<!\bRs\.)\s+")


@dataclass(frozen=True)
class Facts:
    amounts: frozenset[int]  # rupees, any sign
    percents: frozenset[float]  # in percent units: 22.36 means 22.36%
    integers: frozenset[int]  # counts, account codes, years


@dataclass(frozen=True)
class Mention:
    raw: str
    kind: str  # inr | pct | int
    value: float
    step: float  # precision as written: the fact must round to the value at this step


def _parse(number: str) -> tuple[float, float]:
    digits = number.replace(",", "")
    decimals = len(digits.split(".")[1]) if "." in digits else 0
    return float(digits), 10.0 ** -decimals


def _blank(text: str, start: int, end: int) -> str:
    return text[:start] + " " * (end - start) + text[end:]


def extract_numbers(text: str) -> tuple[Mention, ...]:
    text = NOT_NUMBERS.sub(lambda m: " " * len(m.group()), text)
    found: list[tuple[int, Mention]] = []
    for m in MONEY.finditer(text):
        value, step = _parse(m.group("a") or m.group("b"))
        unit = UNITS.get((m.group("ua") or m.group("ub") or "").lower(), 1)
        found.append((m.start(), Mention(m.group().strip(), "inr", value * unit, step * unit)))
    for m in MONEY.finditer(text):
        text = _blank(text, m.start(), m.end())
    for m in PERCENT.finditer(text):
        value, step = _parse(m.group("n"))
        found.append((m.start(), Mention(m.group().strip(), "pct", value, step)))
        text = _blank(text, m.start(), m.end())
    for m in PLAIN.finditer(text):
        value, step = _parse(m.group())
        found.append((m.start(), Mention(m.group(), "int", value, step)))
    return tuple(mention for _, mention in sorted(found, key=lambda x: x[0]))


def _near(value: float, step: float, candidates: frozenset) -> bool:
    return any(abs(abs(c) - value) <= step / 2 + 1e-9 for c in candidates)


def grounded(m: Mention, facts: Facts) -> bool:
    if m.kind == "inr":
        return _near(m.value, m.step, facts.amounts)
    if m.kind == "pct":
        return _near(m.value, m.step, facts.percents)
    return m.value in facts.integers or m.value in {abs(a) for a in facts.amounts}


def ungrounded(text: str, facts: Facts) -> tuple[Mention, ...]:
    return tuple(m for m in extract_numbers(text) if not grounded(m, facts))


def strip_ungrounded(text: str, facts: Facts) -> str:
    """Last resort after the retries: drop every sentence that still carries an ungrounded number."""
    return " ".join(s for s in SENTENCE_END.split(text.strip()) if not ungrounded(s, facts))
