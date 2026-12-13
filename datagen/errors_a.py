"""Error planter A: injects booking errors into November and records the fix for each.

Every injector takes the ledger and returns a *new* ledger plus a PlantedError. The
erroneous JE(s) carry the error id as a tag; supporting JEs carry "<id>:related".
The correcting entry is always computed as (right lines - wrong lines).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import timedelta
from typing import Callable, Sequence

from datagen import coa
from datagen.entries import invoice_lines
from datagen.ledger import CURR, JE, Ctx, Line, correcting_lines, month_label
from datagen.profiles import VENDORS, Vendor, vendor

Ledger = tuple[JE, ...]
_BY_NAME = {v.name: v for v in VENDORS}
FREIGHT_INWARD = "5100"


@dataclass(frozen=True)
class PlantedError:
    error_id: str
    type: str
    description: str
    correct_entry: tuple[Line, ...]
    accounts: tuple[str, ...]  # non-control accounts the error misstates

    @property
    def amount(self) -> int:
        return max((ln.debit or ln.credit) for ln in self.correct_entry if ln.account in self.accounts)


class InjectionError(RuntimeError):
    """No suitable target transaction exists for this error in this seed."""


# --- helpers ----------------------------------------------------------------
def _is_nov(je: JE) -> bool:
    return (je.posting_date.year, je.posting_date.month) == CURR


def _has_error_tag(je: JE) -> bool:
    return any(t.startswith("E") for t in je.tags)


def _nov_invoices(ledger: Ledger, vendors: Sequence[Vendor]) -> list[JE]:
    names = {v.name for v in vendors}
    return [je for je in ledger if _is_nov(je) and je.key.startswith("inv:") and je.counterparty in names
            and not _has_error_tag(je)]


def _swap(ledger: Ledger, old: JE, new: JE | None) -> Ledger:
    return tuple(x for x in (new if j is old else j for j in ledger) if x is not None)


def _tag(je: JE, tag: str) -> JE:
    return replace(je, tags=je.tags + (tag,))


def _next_doc(ledger: Ledger, prefix: str) -> str:
    nums = [int(m.group(1)) for je in ledger if (m := re.fullmatch(rf"{prefix}/26-27/(\d+)", je.doc_no))]
    return f"{prefix}/26-27/{max(nums, default=0) + 1:04d}"


def _primary(lines: Sequence[Line]) -> tuple[str, ...]:
    return tuple(sorted({ln.account for ln in lines} - coa.CONTROL_ACCOUNTS))


def _pick(ctx: Ctx, candidates: list[JE], what: str) -> JE:
    if not candidates:
        raise InjectionError(f"no candidate transaction for {what}")
    return ctx.rng.choice(sorted(candidates, key=lambda j: (j.posting_date, j.doc_no)))


# --- injectors --------------------------------------------------------------
def duplicate(ledger: Ledger, ctx: Ctx, eid: str, vendor_codes: Sequence[str]) -> tuple[Ledger, PlantedError]:
    cands = [j for j in _nov_invoices(ledger, [vendor(c) for c in vendor_codes]) if j.posting_date.day <= 24]
    orig = _pick(ctx, cands, "duplicate")
    doc = orig.doc_no if ctx.style == "full" else ctx.rng.choice(
        (orig.doc_no.replace("/", "-"), orig.doc_no.lower(), orig.doc_no.replace("/26-27/", "/")))
    dup = replace(orig, posting_date=orig.posting_date + timedelta(days=ctx.rng.randint(2, 6)), doc_no=doc,
                  tags=(eid,), key=f"dup:{orig.doc_no}")
    new_ledger = _swap(ledger, orig, _tag(orig, f"{eid}:related")) + (dup,)
    fix = correcting_lines(dup.lines, ())
    return new_ledger, PlantedError(eid, "duplicate", f"{orig.counterparty} invoice {orig.doc_no} entered twice",
                                    fix, _primary(fix))


def wrong_period(ledger: Ledger, ctx: Ctx, eid: str, vendor_code: str) -> tuple[Ledger, PlantedError]:
    v = vendor(vendor_code)
    this_month = _pick(ctx, _nov_invoices(ledger, [v]), "wrong_period")
    net = this_month.amount_on(v.home_account)
    posting = this_month.posting_date.replace(day=ctx.rng.randint(24, 28))
    wrong = invoice_lines(v, net)
    je = JE(posting, "AP", wrong, counterparty=v.name, doc_no=_next_doc(ledger, v.doc_prefix), doc_date=posting,
            narration=ctx.narr(f"{v.description} for Dec-2026 - {v.name}", f"{v.description} Dec-26", v.name),
            tags=(eid,), key=f"inv:early:{v.code}")
    fix = correcting_lines(wrong, invoice_lines(v, net, account=coa.PREPAID))
    return ledger + (je,), PlantedError(eid, "wrong_period",
                                        f"December {v.description.lower()} from {v.name} booked in November",
                                        fix, _primary(fix))


def misclass_capex(ledger: Ledger, ctx: Ctx, eid: str) -> tuple[Ledger, PlantedError]:
    orig = _pick(ctx, [j for j in ledger if "B08" in j.tags], "misclass_capex")
    wrong = tuple(replace(ln, account=coa.OFFICE_SUPPLIES) if ln.account == coa.COMPUTERS else ln
                  for ln in orig.lines)
    fix = correcting_lines(wrong, orig.lines)
    return _swap(ledger, orig, _tag(replace(orig, lines=wrong), eid)), PlantedError(
        eid, "misclassification", "Laptops (capital asset) expensed to Office Supplies", fix, _primary(fix))


def misclass_vendor(ledger: Ledger, ctx: Ctx, eid: str, vendor_codes: Sequence[str],
                    wrong_account: str) -> tuple[Ledger, PlantedError]:
    orig = _pick(ctx, _nov_invoices(ledger, [vendor(c) for c in vendor_codes]), "misclass_vendor")
    home = _BY_NAME[orig.counterparty].home_account
    wrong = tuple(replace(ln, account=wrong_account) if ln.account == home else ln for ln in orig.lines)
    fix = correcting_lines(wrong, orig.lines)
    return _swap(ledger, orig, _tag(replace(orig, lines=wrong), eid)), PlantedError(
        eid, "misclassification",
        f"{orig.counterparty} invoice {orig.doc_no} posted to {coa.BY_CODE[wrong_account].name} "
        f"instead of {coa.BY_CODE[home].name}", fix, _primary(fix))


def accrual_not_reversed(ledger: Ledger, ctx: Ctx, eid: str, vendor_code: str) -> tuple[Ledger, PlantedError]:
    prev = f"{CURR[0]}-{CURR[1] - 1:02d}"
    reversal = next((j for j in ledger if j.key == f"rev:{vendor_code}:{prev}"), None)
    accrual = next((j for j in ledger if j.key == f"acc:{vendor_code}:{prev}"), None)
    if reversal is None or accrual is None:
        raise InjectionError("accrual/reversal pair not found")
    new_ledger = _swap(_swap(ledger, reversal, None), accrual, _tag(accrual, eid))
    v = vendor(vendor_code)
    return new_ledger, PlantedError(
        eid, "accrual_not_reversed",
        f"{month_label(CURR[0], CURR[1] - 1)} accrual for {v.name} not reversed; actual bill also booked",
        reversal.lines, _primary(reversal.lines))


def _transpositions(n: int) -> list[int]:
    """Adjacent-digit swaps of n that change it by at least 9,000 and keep a leading non-zero."""
    s = str(n)
    swaps = [s[:i] + s[i + 1] + s[i] + s[i + 2:] for i in range(len(s) - 1) if s[i] != s[i + 1]]
    return [int(t) for t in swaps if t[0] != "0" and abs(int(t) - n) >= 9_000]


def transposition(ledger: Ledger, ctx: Ctx, eid: str) -> tuple[Ledger, PlantedError]:
    paid = {j.key[4:] for j in ledger if j.key.startswith("pay:")}
    cands = [j for j in _nov_invoices(ledger, VENDORS) if j.doc_no not in paid and not j.tags
             and _transpositions(j.amount_on(_BY_NAME[j.counterparty].home_account))
             and j.amount_on(_BY_NAME[j.counterparty].home_account) >= 50_000]
    orig = _pick(ctx, cands, "transposition")
    v = _BY_NAME[orig.counterparty]
    true_net = orig.amount_on(v.home_account)
    wrong_net = ctx.rng.choice(_transpositions(true_net))
    wrong = invoice_lines(v, wrong_net)
    fix = correcting_lines(wrong, orig.lines)
    return _swap(ledger, orig, _tag(replace(orig, lines=wrong), eid)), PlantedError(
        eid, "transposition", f"{v.name} invoice {orig.doc_no} keyed as {wrong_net:,} instead of {true_net:,}",
        fix, _primary(fix))


# --- plans ------------------------------------------------------------------
Injector = Callable[[Ledger, Ctx, str], tuple[Ledger, PlantedError]]

# Targeted injectors run first; transpositions pick from whatever untouched invoices remain, so they go last.
_EASY: tuple[Injector, ...] = (
    lambda l, c, e: duplicate(l, c, e, ["V008"]),
    lambda l, c, e: wrong_period(l, c, e, "V001"),
    misclass_capex,
    lambda l, c, e: accrual_not_reversed(l, c, e, "V012"),
)
_MEDIUM = _EASY + (
    lambda l, c, e: duplicate(l, c, e, ["V010"]),  # small: usually below threshold
    lambda l, c, e: misclass_vendor(l, c, e, ["V021"], FREIGHT_INWARD),
)
_HARD = _MEDIUM + (
    # Moves an ad invoice out of Advertising: can offset E01 there and hide both from flux.
    lambda l, c, e: misclass_vendor(l, c, e, ["V008", "V009"], coa.TRAVEL),
    lambda l, c, e: wrong_period(l, c, e, "V005"),
    lambda l, c, e: duplicate(l, c, e, ["V022", "V023", "V024"]),
)
PLANS: dict[str, tuple[Injector, ...]] = {
    "easy": _EASY + (transposition,),
    "medium": _MEDIUM + (transposition,),
    "hard": _HARD + (transposition, transposition),
}


def inject_errors(ledger: Ledger, ctx: Ctx, difficulty: str) -> tuple[Ledger, tuple[PlantedError, ...]]:
    errors: list[PlantedError] = []
    for i, injector in enumerate(PLANS[difficulty], start=1):
        ledger, err = injector(ledger, ctx, f"E{i:02d}")
        errors.append(err)
    return ledger, tuple(errors)
