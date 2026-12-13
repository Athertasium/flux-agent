"""Correcting-entry builders, one per error type. Shared by the rules detectors and the LLM agent,
so every proposed entry is computed by code from the journal itself.

Each builder raises FixError (with a message meant for the caller) when the journal does not fit.
"""
from __future__ import annotations

from core.findings import EntryLine, entry_from_net
from detectors.index import Index, Journal


class FixError(ValueError):
    pass


def reverse_journal(j: Journal) -> tuple[EntryLine, ...]:
    """Duplicate: undo every line of the second posting."""
    return entry_from_net({a: -j.amount_on(a) for a in {ln.account_code for ln in j.lines}})


def move_to_prepaid(ix: Index, j: Journal) -> tuple[EntryLine, ...]:
    """Wrong period (early): move the bill's expense to prepaid."""
    p = j.primary
    if ix.prepaid_account is None:
        raise FixError("no prepaid expenses account in the trial balance")
    if not ix.is_expense(p.account_code):
        raise FixError(f"{j.je_id} is not posted to an expense account")
    return entry_from_net({ix.prepaid_account: p.debit, p.account_code: -p.debit})


def reclass(ix: Index, j: Journal, to_account: str) -> tuple[EntryLine, ...]:
    """Misclassification: move the bill's main line to the right account."""
    p = j.primary
    if to_account not in ix.account_types:
        raise FixError(f"account {to_account} is not in the trial balance")
    if to_account == p.account_code:
        raise FixError(f"{j.je_id} is already posted to {to_account}")
    return entry_from_net({to_account: p.debit, p.account_code: -p.debit})


def accrual_target(ix: Index, j: Journal) -> tuple[str, int]:
    """For an accrual journal (Dr X / Cr accrued expenses) return (X, amount)."""
    acc = ix.accrued_account
    if acc is None or len(j.lines) != 2 or j.amount_on(acc) >= 0:
        raise FixError(f"{j.je_id} is not an accrual (expected Dr expense / Cr accrued expenses)")
    other = next(ln for ln in j.lines if ln.account_code != acc)
    if not other.debit:
        raise FixError(f"{j.je_id} does not debit an expense")
    return other.account_code, other.debit


def reverse_accrual(ix: Index, j: Journal) -> tuple[EntryLine, ...]:
    """Accrual not reversed: post the missing reversal."""
    account, amount = accrual_target(ix, j)
    return entry_from_net({ix.accrued_account or "": amount, account: -amount})


def rekey_amount(ix: Index, j: Journal, true_net: int) -> tuple[EntryLine, ...]:
    """Transposition: re-derive the bill at the true net amount (same accounts and tax rates)."""
    vendor = ix.vendors_by_name.get(j.counterparty)
    if vendor is None:
        raise FixError(f"{j.je_id} has no vendor in the vendor master, so tax rates are unknown")
    if true_net <= 0 or true_net == j.primary.debit:
        raise FixError("true amount must be a positive amount different from the posted one")
    p = j.primary
    debits = [ln for ln in j.lines if ln.debit and ln is not p]
    credits = sorted((ln for ln in j.lines if ln.credit), key=lambda ln: -ln.credit)
    gst, tds = round(true_net * vendor.gst_rate), round(true_net * vendor.tds_rate)
    right: dict[str, int] = {p.account_code: true_net, credits[0].account_code: -(true_net + gst - tds)}
    if debits:
        right[debits[0].account_code] = gst
    if len(credits) > 1:
        right[credits[1].account_code] = -tds
    accounts = set(right) | {ln.account_code for ln in j.lines}
    return entry_from_net({a: right.get(a, 0) - j.amount_on(a) for a in accounts})


def misstated_accounts(j: Journal, entry: tuple[EntryLine, ...]) -> tuple[str, ...]:
    """Accounts an error misstates: the fix's accounts minus a bill's tax and payable lines."""
    side = {ln.account_code for ln in j.lines if ln is not j.primary} if j.source == "AP" else set()
    return tuple(sorted({ln.account for ln in entry} - side))
