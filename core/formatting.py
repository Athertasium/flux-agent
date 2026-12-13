"""Indian-style number formatting: ₹12,34,567 / ₹12.35L / ₹1.20 Cr."""
from __future__ import annotations

LAKH = 100_000
CRORE = 10_000_000


def indian_group(n: int) -> str:
    """1234567 -> '12,34,567' (last three digits, then pairs)."""
    s = str(abs(n))
    if len(s) <= 3:
        body = s
    else:
        head, tail = s[:-3], s[-3:]
        pairs = []
        while len(head) > 2:
            pairs.insert(0, head[-2:])
            head = head[:-2]
        body = ",".join([head] + pairs + [tail])
    return ("-" if n < 0 else "") + body


def inr(n: int) -> str:
    return ("-₹" if n < 0 else "₹") + indian_group(abs(n))


def inr_short(n: int) -> str:
    sign, a = ("-" if n < 0 else ""), abs(n)
    if a >= CRORE:
        return f"{sign}₹{a / CRORE:.2f} Cr"
    if a >= LAKH:
        return f"{sign}₹{a / LAKH:.2f}L"
    if a >= 1_000:
        return f"{sign}₹{a / 1_000:.1f}K"
    return f"{sign}₹{a}"


def pct(x: float | None) -> str:
    return "new" if x is None else f"{x:+.1%}"
