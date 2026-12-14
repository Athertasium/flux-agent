"""Error planter B: the held-out test set (milestone 7).

Written separately from planter A, with the same five error types and the same contract (a new ledger plus a
PlantedError per error), but different targets and templates: other vendors and accounts, duplicates posted
weeks later under a re-keyed document number, early bills whose narration gives a service period instead of a
month name, transpositions that swap non-adjacent digits, and hard cases A does not have (an error inside an
account that also has a real business change, two errors that offset each other, errors below threshold).
Detectors were never tuned on this planter.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from typing import Callable, Sequence

from datagen import coa
from datagen.entries import invoice_lines
from datagen.errors_a import InjectionError, PlantedError
from datagen.ledger import CURR, JE, Ctx, correcting_lines, month_label
from datagen.brand_b import VENDORS_B as VENDORS
from datagen.brand_b import vendor_b as vendor
from datagen.profiles import Vendor

Ledger = tuple[JE, ...]
_BY_NAME = {v.name: v for v in VENDORS}


def _in_curr(je: JE) -> bool:
    return (je.posting_date.year, je.posting_date.month) == CURR


def _bills(ledger: Ledger, codes: Sequence[str]) -> list[JE]:
    names = {vendor(c).name for c in codes}
    return sorted((j for j in ledger if _in_curr(j) and j.key.startswith("inv:") and j.counterparty in names
                   and not any(t.startswith("E") for t in j.tags)), key=lambda j: (j.posting_date, j.doc_no))


def _choose(ctx: Ctx, options: list[JE], what: str) -> JE:
    if not options:
        raise InjectionError(f"planter B: nothing to plant {what} on")
    return options[ctx.rng.randrange(len(options))]


def _replace_je(ledger: Ledger, old: JE, new: JE | None) -> Ledger:
    return tuple(x for x in (new if j is old else j for j in ledger) if x is not None)


def _mark(je: JE, tag: str) -> JE:
    return replace(je, tags=je.tags + (tag,))


def _misstated(lines: Sequence) -> tuple[str, ...]:
    return tuple(sorted({ln.account for ln in lines} - coa.CONTROL_ACCOUNTS))


def _rekeyed(doc_no: str, ctx: Ctx) -> str:
    """How a clerk re-keys a document number the second time round."""
    return ctx.rng.choice((f"{doc_no}A", f"{doc_no} ", doc_no.replace("-", ""), doc_no.replace("-0", "-")))


def _next_number(ledger: Ledger, prefix: str) -> str:
    """The vendor's next bill number in its own series (B format: LRH-00012)."""
    used = [int(n) for j in ledger if j.doc_no.startswith(f"{prefix}-") and (n := j.doc_no[len(prefix) + 1:]).isdigit()]
    return f"{prefix}-{max(used, default=0) + 1:05d}"


# --- injectors ------------------------------------------------------------------------------------
def double_entry(ledger: Ledger, ctx: Ctx, eid: str, codes: Sequence[str]) -> tuple[Ledger, PlantedError]:
    """The same bill entered again 8-18 days later in the month, document number re-keyed."""
    first = _choose(ctx, [j for j in _bills(ledger, codes) if j.posting_date.day <= 22], "a duplicate")
    gap = ctx.rng.randint(8, min(18, 30 - first.posting_date.day))  # the second entry stays in November
    again = replace(first, posting_date=first.posting_date + timedelta(days=gap),
                    doc_no=_rekeyed(first.doc_no, ctx), tags=(eid,), key=f"dupb:{first.doc_no}")
    fix = correcting_lines(again.lines, ())
    return _replace_je(ledger, first, _mark(first, f"{eid}:related")) + (again,), PlantedError(
        eid, "duplicate", f"bill {first.doc_no} from {first.counterparty} keyed in a second time", fix,
        _misstated(fix))


def booked_early(ledger: Ledger, ctx: Ctx, eid: str, code: str) -> tuple[Ledger, PlantedError]:
    """Next month's bill posted this month; the narration gives the service period, not a month name."""
    v = vendor(code)
    model = _choose(ctx, _bills(ledger, [code]), "an early bill")
    net = model.amount_on(v.home_account)
    day = ctx.rng.randint(18, 29)
    posting = model.posting_date.replace(day=day)
    period = "01.12.2026 to 31.12.2026"
    lines = invoice_lines(v, net)
    je = JE(posting, "AP", lines, counterparty=v.name, doc_no=_next_number(ledger, v.doc_prefix), doc_date=posting,
            narration=ctx.narr(f"{v.name} - service period {period}", f"svc {period}", v.description),
            tags=(eid,), key=f"inv:earlyb:{code}")
    fix = correcting_lines(lines, invoice_lines(v, net, account=coa.PREPAID))
    return ledger + (je,), PlantedError(eid, "wrong_period", f"{v.name} bill for December posted in November",
                                        fix, _misstated(fix))


def wrong_account(ledger: Ledger, ctx: Ctx, eid: str, codes: Sequence[str], to: str) -> tuple[Ledger, PlantedError]:
    """A bill's expense line posted to another expense account."""
    bill = _choose(ctx, _bills(ledger, codes), "a misposting")
    home = _BY_NAME[bill.counterparty].home_account
    wrong = tuple(replace(ln, account=to) if ln.account == home else ln for ln in bill.lines)
    fix = correcting_lines(wrong, bill.lines)
    return _replace_je(ledger, bill, _mark(replace(bill, lines=wrong), eid)), PlantedError(
        eid, "misclassification", f"{bill.counterparty} bill {bill.doc_no} charged to "
        f"{coa.BY_CODE[to].name} instead of {coa.BY_CODE[home].name}", fix, _misstated(fix))


def accrual_left_open(ledger: Ledger, ctx: Ctx, eid: str, code: str) -> tuple[Ledger, PlantedError]:
    y, m = CURR
    prev = f"{y}-{m - 1:02d}"
    accrual = next((j for j in ledger if j.key == f"acc:{code}:{prev}"), None)
    reversal = next((j for j in ledger if j.key == f"rev:{code}:{prev}"), None)
    if accrual is None or reversal is None:
        raise InjectionError(f"planter B: no accrual pair for {code}")
    v: Vendor = vendor(code)
    return _replace_je(_replace_je(ledger, reversal, None), accrual, _mark(accrual, eid)), PlantedError(
        eid, "accrual_not_reversed", f"{v.name}: the {month_label(y, m - 1)} accrual was left open when the "
        "actual bill arrived", reversal.lines, _misstated(reversal.lines))


def _far_swaps(n: int) -> list[int]:
    """Swap digits two places apart (1,23,456 -> 1,25,436): a keying slip A never makes."""
    s = str(n)
    out = [s[:i] + s[i + 2] + s[i + 1] + s[i] + s[i + 3:] for i in range(len(s) - 2) if s[i] != s[i + 2]]
    return [int(t) for t in out if t[0] != "0" and abs(int(t) - n) >= 50_000]


def digits_swapped(ledger: Ledger, ctx: Ctx, eid: str) -> tuple[Ledger, PlantedError]:
    paid = {j.key[4:] for j in ledger if j.key.startswith("pay:")}
    options = [j for j in _bills(ledger, [v.code for v in VENDORS]) if j.doc_no not in paid and not j.tags
               and _far_swaps(j.amount_on(_BY_NAME[j.counterparty].home_account))]
    bill = _choose(ctx, options, "a digit swap")
    v = _BY_NAME[bill.counterparty]
    true_net = bill.amount_on(v.home_account)
    keyed = ctx.rng.choice(_far_swaps(true_net))
    wrong = invoice_lines(v, keyed)
    fix = correcting_lines(wrong, bill.lines)
    return _replace_je(ledger, bill, _mark(replace(bill, lines=wrong), eid)), PlantedError(
        eid, "transposition", f"{v.name} bill {bill.doc_no} keyed as {keyed:,} instead of {true_net:,}", fix,
        _misstated(fix))


# --- plans ----------------------------------------------------------------------------------------
Injector = Callable[[Ledger, Ctx, str], tuple[Ledger, PlantedError]]

_EASY: tuple[Injector, ...] = (
    lambda l, c, e: double_entry(l, c, e, ["V012"]),  # advisory bill, 2.5L
    lambda l, c, e: booked_early(l, c, e, "V014"),  # December audit fee
    lambda l, c, e: wrong_account(l, c, e, ["V009"], coa.REPAIRS),  # social media bill to Repairs
    lambda l, c, e: accrual_left_open(l, c, e, "V002"),  # electricity
)
_MEDIUM = _EASY + (
    lambda l, c, e: double_entry(l, c, e, ["V011"]),  # small cab bill: below threshold, out of flux scope
    lambda l, c, e: wrong_account(l, c, e, ["V018"], coa.LEGAL),  # lands in Legal, which has a real change
)
_HARD = _MEDIUM + (
    lambda l, c, e: double_entry(l, c, e, ["V005"]),  # Nimbus seats, whose price also rose (B05)
    lambda l, c, e: wrong_account(l, c, e, ["V008"], coa.TRAVEL),  # these two move ad and travel spend
    lambda l, c, e: wrong_account(l, c, e, ["V010"], coa.ADVERTISING),  # in opposite directions: may offset
    lambda l, c, e: booked_early(l, c, e, "V019"),  # catering: small, may stay below threshold
)
PLANS: dict[str, tuple[Injector, ...]] = {
    "easy": _EASY + (digits_swapped,),
    "medium": _MEDIUM + (digits_swapped,),
    "hard": _HARD + (digits_swapped, digits_swapped),
}


def inject_errors(ledger: Ledger, ctx: Ctx, difficulty: str) -> tuple[Ledger, tuple[PlantedError, ...]]:
    errors: list[PlantedError] = []
    for i, injector in enumerate(PLANS[difficulty], start=1):
        ledger, err = injector(ledger, ctx, f"E{i:02d}")
        errors.append(err)
    return ledger, tuple(errors)
