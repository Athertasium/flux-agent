"""Assemble the error-free ledger (baseline + business changes), Apr to Nov."""
from __future__ import annotations

from datagen.business_changes import november_extras, november_scenario
from datagen.ledger import CURR, JE, MONTHS, Ctx
from datagen.month_end import (depreciation, expense_claims_month, fixed_month_end, insurance_purchase,
                               opening_entry, statutory_payments)
from datagen.payroll import build_salaries, payroll_month
from datagen.profiles import Customer
from datagen.purchases import accrued_vendors, adhoc_vendors_month, fixed_vendors_month, multi_vendors_month
from datagen.sales import cogs_and_purchases, sales_month

OPENING_LOAN = 5_000_000
LOAN_PRINCIPAL = 120_000


def build_clean_ledger(ctx: Ctx, customers: tuple[Customer, ...]) -> tuple[JE, ...]:
    scenario = november_scenario()
    salaries = build_salaries(ctx.rng)
    ledger: list[JE] = [opening_entry(), insurance_purchase(ctx)]
    for i, (y, m) in enumerate(MONTHS):
        sales, product_net = sales_month(ctx, y, m, customers, scenario)
        ledger.extend(sales)
        ledger.extend(cogs_and_purchases(ctx, y, m, product_net, scenario))
        ledger.extend(fixed_vendors_month(ctx, y, m, scenario))
        ledger.extend(multi_vendors_month(ctx, y, m))
        ledger.extend(adhoc_vendors_month(ctx, y, m))
        ledger.extend(payroll_month(ctx, y, m, salaries, scenario))
        ledger.extend(expense_claims_month(ctx, y, m))
        ledger.extend(fixed_month_end(ctx, y, m, OPENING_LOAN - i * LOAN_PRINCIPAL))
        if (y, m) == CURR:
            ledger.extend(november_extras(ctx, ledger))
    ledger.extend(accrued_vendors(ctx))
    ledger.extend(depreciation(ctx, ledger))
    ledger.extend(statutory_payments(ctx, ledger))
    return tuple(ledger)
