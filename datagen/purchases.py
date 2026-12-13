"""Operating vendor bills: fixed monthly, multi-invoice, ad hoc, and accrued vendors."""
from __future__ import annotations

from datagen import coa
from datagen.entries import bill, vendor_invoice, vendor_payment
from datagen.ledger import MONTHS, JE, Ctx, cr, dr, in_window, month_end, month_label, next_month, working_day
from datagen.profiles import VENDORS, Vendor, vendor
from datagen.scenario import Scenario


def _narr(ctx: Ctx, v: Vendor, label: str) -> str:
    return ctx.narr(f"{v.description} for {label} - {v.name}", f"{v.description} {label}", v.name)


def fixed_vendors_month(ctx: Ctx, y: int, m: int, scenario: Scenario) -> list[JE]:
    entries: list[JE] = []
    label = month_label(y, m)
    for v in VENDORS:
        if v.pattern != "fixed" or v.base_amount == 0:
            continue
        net = scenario.amount_for(v.code, (y, m), ctx.jitter(v.base_amount, v.jitter))
        tags = scenario.tag(f"vendor:{v.code}", (y, m))
        entries.extend(bill(ctx, v, working_day(y, m, v.day), net, _narr(ctx, v, label), tags=tags))
    return entries


def multi_vendors_month(ctx: Ctx, y: int, m: int) -> list[JE]:
    entries: list[JE] = []
    for v in VENDORS:
        if v.pattern != "multi":
            continue
        for _ in range(max(1, v.per_month + ctx.rng.randint(-1, 1) if v.per_month > 2 else v.per_month)):
            net = ctx.jitter(v.base_amount, v.jitter)
            narration = ctx.narr(f"{v.description} - {v.name}", v.description, v.name)
            entries.extend(bill(ctx, v, ctx.rand_day(y, m, hi=28), net, narration))
    return entries


def adhoc_vendors_month(ctx: Ctx, y: int, m: int) -> list[JE]:
    """Legal retainer every other month or so; a small IT hardware buy in some months."""
    entries: list[JE] = []
    legal = vendor("V013")
    if ctx.rng.random() < 0.5:
        entries.extend(bill(ctx, legal, ctx.rand_day(y, m), ctx.jitter(legal.base_amount, legal.jitter),
                            ctx.narr("Legal retainer - contract vetting", "Legal retainer", legal.name)))
    if (y, m) in ((2026, 7), (2026, 10)):
        it = vendor("V017")
        entries.extend(bill(ctx, it, ctx.rand_day(y, m), ctx.jitter(it.base_amount, 0.1),
                            ctx.narr("2x network switches and UPS - capitalised", "Network switches", it.name)))
    return entries


def accrued_vendors(ctx: Ctx) -> list[JE]:
    """Month-end accrual, 1st-of-month reversal, then the actual bill in the following month."""
    entries: list[JE] = []
    for v in (x for x in VENDORS if x.pattern == "accrued"):
        for y, m in MONTHS:
            label = month_label(y, m)
            est = v.base_amount
            entries.append(JE(month_end(y, m), "JOURNAL", (dr(v.home_account, est), cr(coa.ACCRUED, est)),
                              doc_no=ctx.doc("JV"), doc_date=month_end(y, m),
                              narration=ctx.narr(f"Provision for {v.description.lower()} - {label}",
                                                 f"Prov {v.description} {label}", "Provision"),
                              key=f"acc:{v.code}:{y}-{m:02d}"))
            ny, nm = next_month(y, m)
            rev_date = working_day(ny, nm, 1)
            if in_window(rev_date):
                entries.append(JE(rev_date, "JOURNAL", (dr(coa.ACCRUED, est), cr(v.home_account, est)),
                                  doc_no=ctx.doc("JV"), doc_date=rev_date,
                                  narration=ctx.narr(f"Reversal of {label} provision - {v.description.lower()}",
                                                     f"Rev prov {label}", "Reversal"),
                                  key=f"rev:{v.code}:{y}-{m:02d}"))
            bill_date = working_day(ny, nm, v.day)
            if in_window(bill_date):
                actual = ctx.jitter(v.base_amount, v.jitter)
                inv = vendor_invoice(ctx, v, bill_date, actual, _narr(ctx, v, label))
                pay = vendor_payment(ctx, v, inv)
                entries.extend([inv] + ([pay] if pay else []))
    return entries
