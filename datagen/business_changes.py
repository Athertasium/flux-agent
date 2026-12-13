"""Real November business changes. The agent must explain these, not 'correct' them."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Sequence

from datagen import coa
from datagen.entries import bill, sales_invoice
from datagen.ledger import CURR, JE, Ctx, cr, dr, month_end, working_day
from datagen.profiles import NEW_CUSTOMER, vendor
from datagen.scenario import Scenario


@dataclass(frozen=True)
class BusinessChange:
    id: str
    type: str
    description: str
    accounts: tuple[str, ...]


CHANGES: tuple[BusinessChange, ...] = (
    BusinessChange("B01", "headcount_increase", "6 engineers joined on 1-Nov; payroll and bonus provision up",
                   (coa.SALARIES, coa.EMPLOYER_PF, coa.BONUS)),
    BusinessChange("B02", "seasonal_sales", "Diwali season: product sales ~25% higher, COGS follows",
                   (coa.PRODUCT_SALES, coa.COGS)),
    BusinessChange("B03", "new_customer", "New customer Orion Smart Retail onboarded (6 service invoices)",
                   (coa.SERVICE_REV,)),
    BusinessChange("B04", "new_insurance_policy", "Group health policy bought 1-Nov, prepaid and amortised monthly",
                   (coa.INSURANCE, coa.PREPAID_INS)),
    BusinessChange("B05", "vendor_price_increase", "CloudStack seats expanded for new hires (1.10L to 1.65L/month)",
                   (coa.SOFTWARE,)),
    BusinessChange("B06", "one_off_legal", "Legal fees for a customer contract dispute", (coa.LEGAL,)),
    BusinessChange("B07", "festive_promotion", "Diwali gift hampers for key clients", (coa.BUS_PROMO,)),
    BusinessChange("B08", "capex_purchase", "Laptops for the 6 new hires (capital asset)", (coa.COMPUTERS,)),
    BusinessChange("B09", "bonus_payout", "Diwali bonus paid out of the bonus provision", (coa.BONUS_PROV,)),
)

HEALTH_PREMIUM = 720_000
LEGAL_DISPUTE_FEE = 380_000
GIFTING = 280_000
LAPTOPS = 350_000


def november_scenario() -> Scenario:
    return Scenario(
        headcount={CURR: 54},
        product_scale={CURR: 1.25},
        vendor_amount={("V005", CURR): 165_000},
        tags={("payroll", CURR): "B01", ("product_sales", CURR): "B02", ("cogs", CURR): "B02",
              ("vendor:V005", CURR): "B05"},
    )


def november_extras(ctx: Ctx, ledger_so_far: Sequence[JE]) -> list[JE]:
    y, m = CURR
    entries: list[JE] = []
    for _ in range(NEW_CUSTOMER.per_month):
        entries.extend(sales_invoice(ctx, NEW_CUSTOMER, ctx.rand_day(y, m, lo=5),
                                     ctx.jitter(NEW_CUSTOMER.avg_invoice, 0.1), ("B03",)))
    entries.extend(_health_policy(ctx))
    legal = vendor("V013")
    entries.extend(bill(ctx, legal, working_day(y, m, 18), LEGAL_DISPUTE_FEE,
                        ctx.narr("Arbitration fees - dispute with distributor (matter 2026/41)",
                                 "Arbitration fees", legal.name), tags=("B06",)))
    gifts = vendor("V026")
    entries.extend(bill(ctx, gifts, working_day(y, m, 6), GIFTING,
                        ctx.narr("Diwali gift hampers for key clients", "Diwali hampers", gifts.name),
                        tags=("B07",)))
    it = vendor("V017")
    entries.extend(bill(ctx, it, working_day(y, m, 3), LAPTOPS,
                        ctx.narr("6x laptops for new joiners (asset tags NB-061 to NB-066)", "Laptops x6",
                                 it.name), tags=("B08",)))
    entries.append(_bonus_payout(ctx, ledger_so_far))
    return entries


def _health_policy(ctx: Ctx) -> list[JE]:
    y, m = CURR
    start = date(y, m, 1)
    gst = round(HEALTH_PREMIUM * 0.18)
    amort = HEALTH_PREMIUM // 12
    return [
        JE(start, "BANK", (dr(coa.PREPAID_INS, HEALTH_PREMIUM), dr(coa.GST_IN, gst), cr(coa.BANK, HEALTH_PREMIUM + gst)),
           counterparty="SecureLife General Insurance", doc_no=ctx.doc("SLG"), doc_date=start,
           narration=ctx.narr("Group health insurance premium Nov-26 to Oct-27", "Group health premium",
                              "SecureLife"), tags=("B04",), key="ins:health"),
        JE(month_end(y, m), "JOURNAL", (dr(coa.INSURANCE, amort), cr(coa.PREPAID_INS, amort)),
           doc_no=ctx.doc("JV"), doc_date=month_end(y, m),
           narration=ctx.narr("Group health insurance amortisation - Nov-2026", "Health ins amort", "Amortisation"),
           tags=("B04",), key="insamort:health"),
    ]


def _bonus_payout(ctx: Ctx, ledger_so_far: Sequence[JE]) -> JE:
    y, m = CURR
    d = working_day(y, m, 6)
    provision = -sum(je.amount_on(coa.BONUS_PROV) for je in ledger_so_far if je.posting_date < date(y, m, 1))
    return JE(d, "BANK", (dr(coa.BONUS_PROV, provision), cr(coa.BANK, provision)), doc_no=ctx.doc("BP"),
              doc_date=d, narration=ctx.narr("Diwali bonus paid to employees", "Diwali bonus", "Bonus"),
              tags=("B09",), key="bonus:payout")
