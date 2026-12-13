"""Monthly payroll journal, salary payout and bonus provision."""
from __future__ import annotations

import random

from datagen import coa
from datagen.ledger import JE, Ctx, cr, dr, in_window, month_end, month_label, next_month, working_day
from datagen.scenario import Scenario

PF_RATE = 0.12
PF_CAP = 1_800
PROF_TAX = 200
BONUS_RATE = 0.0833
TDS_FREE_GROSS = 60_000
TDS_MARGINAL = 0.20


def build_salaries(rng: random.Random, n: int = 60) -> tuple[int, ...]:
    """Monthly gross salaries; index order is joining order."""
    bands = [(120_000, 200_000)] * 9 + [(60_000, 110_000)] * 27 + [(30_000, 55_000)] * 24
    rng.shuffle(bands)
    return tuple(int(round(rng.randint(lo, hi), -2)) for lo, hi in bands[:n])


def payroll_month(ctx: Ctx, y: int, m: int, salaries: tuple[int, ...], scenario: Scenario) -> list[JE]:
    active = salaries[: scenario.headcount_for((y, m))]
    gross = sum(active)
    pf_each = sum(min(round(PF_RATE * 0.5 * g), PF_CAP) for g in active)
    tds = sum(round(max(0, g - TDS_FREE_GROSS) * TDS_MARGINAL) for g in active)
    pt = PROF_TAX * len(active)
    net = gross - pf_each - tds - pt
    label = month_label(y, m)
    run_date = month_end(y, m)
    tags = scenario.tag("payroll", (y, m))
    entries = [JE(run_date, "PAYROLL",
                  (dr(coa.SALARIES, gross), dr(coa.EMPLOYER_PF, pf_each), cr(coa.PF_PAY, 2 * pf_each),
                   cr(coa.TDS_PAY, tds), cr(coa.PT_PAY, pt), cr(coa.SAL_PAY, net)),
                  doc_no=ctx.doc("PR"), doc_date=run_date,
                  narration=ctx.narr(f"Salary for {label} - {len(active)} employees", f"Payroll {label}", "Payroll"),
                  tags=tags, key=f"payroll:{y}-{m:02d}")]
    bonus = int(round(gross * 0.5 * BONUS_RATE, -2))
    entries.append(JE(run_date, "JOURNAL", (dr(coa.BONUS, bonus), cr(coa.BONUS_PROV, bonus)),
                      doc_no=ctx.doc("JV"), doc_date=run_date,
                      narration=ctx.narr(f"Bonus provision @8.33% of basic - {label}", f"Bonus prov {label}",
                                         "Bonus prov"),
                      tags=tags, key=f"bonus:{y}-{m:02d}"))
    pay_date = working_day(*next_month(y, m), 1)
    if in_window(pay_date):
        entries.append(JE(pay_date, "BANK", (dr(coa.SAL_PAY, net), cr(coa.BANK, net)),
                          doc_no=ctx.doc("BP"), doc_date=pay_date,
                          narration=ctx.narr(f"Salary disbursement for {label}", f"Salary paid {label}", "Salary"),
                          key=f"salpay:{y}-{m:02d}"))
    return entries
