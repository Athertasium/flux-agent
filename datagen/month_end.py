"""Opening balances, recurring month-end journals, expense claims and statutory payments."""
from __future__ import annotations

from datetime import date
from typing import Sequence

from datagen import coa
from datagen.ledger import (FY_START, JE, MONTHS, Ctx, Line, cr, dr, in_window, lines_from_net, month_end,
                            month_label, net_by_account, next_month, working_day)

OPENING: dict[str, int] = {
    coa.BANK: 8_500_000, coa.INVENTORY: 6_000_000, coa.COMPUTERS: 1_800_000, coa.FURNITURE: 1_200_000,
    coa.OFFICE_EQ: 800_000, coa.VEHICLES: 1_500_000, coa.ACC_DEP: -1_400_000, coa.SEC_DEP: 1_260_000,
    coa.TERM_LOAN: -5_000_000, coa.SHARE_CAP: -10_000_000,
}
DEP_RATES = {coa.COMPUTERS: 0.3333, coa.FURNITURE: 0.10, coa.OFFICE_EQ: 0.20, coa.VEHICLES: 0.15}
ANNUAL_PREMIUM = 600_000
LOAN_RATE = 0.105
LOAN_PRINCIPAL = 120_000

CLAIM_TYPES = (  # account, weight, min, max, full, short
    (coa.TRAVEL, 35, 1_500, 18_000, "Local travel & conveyance claim", "Conveyance"),
    (coa.VEHICLE_RUN, 15, 500, 4_000, "Fuel & toll reimbursement", "Fuel"),
    (coa.STAFF_WELFARE, 20, 500, 6_000, "Team lunch / refreshments", "Team lunch"),
    (coa.BUS_PROMO, 15, 2_000, 15_000, "Client meeting expenses", "Client mtg"),
    (coa.MISC, 15, 200, 3_000, "Sundry office expenses", "Sundry"),
)


def opening_entry() -> JE:
    nets = dict(OPENING)
    nets[coa.RET_EARN] = -sum(nets.values())
    return JE(FY_START, "OPENING", lines_from_net(nets), doc_no="OB/26-27", narration="Opening balances",
              key="opening")


def fixed_month_end(ctx: Ctx, y: int, m: int, loan_balance: int) -> list[JE]:
    label, me = month_label(y, m), month_end(y, m)
    amort = ANNUAL_PREMIUM // 12
    interest = round(loan_balance * LOAN_RATE / 12)
    emi_date = working_day(y, m, 5)
    charges = ctx.rng.randrange(3_000, 6_500, 10)
    return [
        JE(me, "JOURNAL", (dr(coa.INSURANCE, amort), cr(coa.PREPAID_INS, amort)), doc_no=ctx.doc("JV"),
           doc_date=me, narration=ctx.narr(f"Insurance amortisation (fire & property policy) - {label}",
                                           f"Ins amort {label}", "Amortisation"), key=f"insamort:{y}-{m:02d}"),
        JE(emi_date, "BANK", (dr(coa.INTEREST, interest), dr(coa.TERM_LOAN, LOAN_PRINCIPAL),
                              cr(coa.BANK, interest + LOAN_PRINCIPAL)), doc_no=ctx.doc("BP"), doc_date=emi_date,
           narration=ctx.narr(f"Term loan EMI - {label}", f"EMI {label}", "EMI"), key=f"emi:{y}-{m:02d}"),
        JE(me, "BANK", (dr(coa.BANK_CHG, charges), cr(coa.BANK, charges)), doc_no=ctx.doc("BP"), doc_date=me,
           narration=ctx.narr(f"Bank charges - {label}", "Bank charges", "Charges"), key=f"bchg:{y}-{m:02d}"),
    ]


def insurance_purchase(ctx: Ctx) -> JE:
    gst = round(ANNUAL_PREMIUM * 0.18)
    return JE(FY_START, "BANK", (dr(coa.PREPAID_INS, ANNUAL_PREMIUM), dr(coa.GST_IN, gst),
                                 cr(coa.BANK, ANNUAL_PREMIUM + gst)),
              counterparty="SecureLife General Insurance", doc_no=ctx.doc("SLG"), doc_date=FY_START,
              narration=ctx.narr("Annual fire & property insurance premium FY26-27", "Insurance premium",
                                 "SecureLife"), key="ins:fy")


def expense_claims_month(ctx: Ctx, y: int, m: int, n: int = 110) -> list[JE]:
    weights = [t[1] for t in CLAIM_TYPES]
    entries = []
    for _ in range(n):
        acct, _, lo, hi, full, short = ctx.rng.choices(CLAIM_TYPES, weights=weights)[0]
        amt = int(round(ctx.rng.randint(lo, hi), -1))
        emp = f"EMP-{ctx.rng.randint(1, 54):03d}"
        d = ctx.rand_day(y, m)
        entries.append(JE(d, "EXP", (dr(acct, amt), cr(coa.BANK, amt)), counterparty=emp,
                          doc_no=ctx.doc("EC"), doc_date=d, narration=ctx.narr(f"{full} - {emp}", short, emp)))
    return entries


def _balance(ledger: Sequence[JE], account: str, before: date) -> int:
    """Balance at the start of `before`; opening balances count as held from day one."""
    return sum(je.amount_on(account) for je in ledger if je.posting_date < before or je.source == "OPENING")


def depreciation(ctx: Ctx, ledger: Sequence[JE]) -> list[JE]:
    """Straight-line on cost held at the start of each month."""
    entries = []
    for y, m in MONTHS:
        start = date(y, m, 1)
        total = sum(round(_balance(ledger, a, start) * r / 12) for a, r in DEP_RATES.items())
        lines = (dr(coa.DEPRECIATION, total), cr(coa.ACC_DEP, total))
        entries.append(JE(month_end(y, m), "JOURNAL", lines, doc_no=ctx.doc("JV"), doc_date=month_end(y, m),
                          narration=ctx.narr(f"Depreciation for {month_label(y, m)} (SLM)",
                                             f"Depn {month_label(y, m)}", "Depreciation"),
                          key=f"dep:{y}-{m:02d}"))
    return entries


def _month_net(ledger: Sequence[JE], y: int, m: int) -> dict[str, int]:
    return net_by_account(ln for je in ledger if (je.posting_date.year, je.posting_date.month) == (y, m)
                          for ln in je.lines)


def statutory_payments(ctx: Ctx, ledger: Sequence[JE]) -> list[JE]:
    """Pay TDS (7th), PT (10th), PF (15th) and net GST (20th) for the previous month."""
    entries: list[JE] = []
    for y, m in MONTHS:
        nets = _month_net(ledger, y, m)
        ny, nm = next_month(y, m)
        label = month_label(y, m)
        for acct, day, what in ((coa.TDS_PAY, 7, "TDS"), (coa.PT_PAY, 10, "Professional tax"),
                                (coa.PF_PAY, 15, "PF")):
            due, d = -nets.get(acct, 0), working_day(ny, nm, day)
            if due > 0 and in_window(d):
                entries.append(JE(d, "BANK", (dr(acct, due), cr(coa.BANK, due)), doc_no=ctx.doc("BP"),
                                  doc_date=d, narration=ctx.narr(f"{what} deposited for {label}",
                                                                 f"{what} {label}", what),
                                  key=f"stat:{acct}:{y}-{m:02d}"))
        output, credit = -nets.get(coa.GST_OUT, 0), nets.get(coa.GST_IN, 0)
        d = working_day(ny, nm, 20)
        if output > 0 and in_window(d):
            used = min(output, credit)
            lines: list[Line] = [dr(coa.GST_OUT, output), cr(coa.GST_IN, used)]
            if output > used:
                lines.append(cr(coa.BANK, output - used))
            entries.append(JE(d, "BANK", tuple(ln for ln in lines if ln.debit or ln.credit), doc_no=ctx.doc("BP"), doc_date=d,
                              narration=ctx.narr(f"GSTR-3B set-off and payment for {label}", f"GST {label}", "GST"),
                              key=f"gst:{y}-{m:02d}"))
    return entries
