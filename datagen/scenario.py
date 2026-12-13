"""Knobs that turn the steady-state baseline into a specific month story."""
from __future__ import annotations

from dataclasses import dataclass, field

YM = tuple[int, int]


@dataclass(frozen=True)
class Scenario:
    base_headcount: int = 48
    headcount: dict[YM, int] = field(default_factory=dict)
    product_scale: dict[YM, float] = field(default_factory=dict)
    vendor_amount: dict[tuple[str, YM], int] = field(default_factory=dict)
    # (kind, ym) -> ground-truth tag, e.g. ("payroll", (2026, 11)) -> "B01"
    tags: dict[tuple[str, YM], str] = field(default_factory=dict)

    def headcount_for(self, ym: YM) -> int:
        return self.headcount.get(ym, self.base_headcount)

    def scale_for(self, ym: YM) -> float:
        return self.product_scale.get(ym, 1.0)

    def amount_for(self, vendor_code: str, ym: YM, default: int) -> int:
        return self.vendor_amount.get((vendor_code, ym), default)

    def tag(self, kind: str, ym: YM) -> tuple[str, ...]:
        t = self.tags.get((kind, ym))
        return (t,) if t else ()
