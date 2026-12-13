"""Hard integrity checks on a generated dataset. Any failure raises IntegrityError."""
from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from datagen.coa import BY_CODE
from datagen.ledger import CURR, PREV

if TYPE_CHECKING:
    from datagen.generate import Dataset


class IntegrityError(AssertionError):
    pass


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise IntegrityError(msg)


def check_dataset(ds: "Dataset") -> None:
    _check_entries(ds)
    _check_tbs(ds)
    _check_gl_rolls_to_tb(ds)
    _check_answer_key(ds)


def _check_entries(ds: "Dataset") -> None:
    ids = [je_id for je_id, _ in ds.ledger]
    _require(len(ids) == len(set(ids)), "duplicate JE ids")
    for je_id, je in ds.ledger:
        _require(je.is_balanced, f"{je_id} does not balance")
        _require(len(je.lines) >= 2, f"{je_id} has fewer than 2 lines")
        for ln in je.lines:
            _require(ln.account in BY_CODE, f"{je_id} uses unknown account {ln.account}")
            _require(ln.debit >= 0 and ln.credit >= 0, f"{je_id} has a negative amount")
            _require((ln.debit == 0) != (ln.credit == 0), f"{je_id} has a line with both/neither sides")
    for err in ds.errors:
        _require(sum(ln.net for ln in err.correct_entry) == 0, f"{err.error_id} correcting entry unbalanced")
        _require(bool(err.correct_entry), f"{err.error_id} has an empty correcting entry")


def _check_tbs(ds: "Dataset") -> None:
    for name, tb in (("tb_prev", ds.tb_prev), ("tb_curr", ds.tb_curr), ("tb_curr_corrected", ds.tb_curr_corrected)):
        _require(sum(r.closing for r in tb) == 0, f"{name} closing balances do not sum to zero")
        _require(sum(r.period_debit for r in tb) == sum(r.period_credit for r in tb), f"{name} period unbalanced")
    prev = {r.code: r.closing for r in ds.tb_prev}
    for r in ds.tb_curr:
        _require(r.opening == prev[r.code], f"tb_curr opening != tb_prev closing for {r.code}")


def _check_gl_rolls_to_tb(ds: "Dataset") -> None:
    activity: dict[tuple[str, str], int] = defaultdict(int)
    for row in ds.gl_rows():
        activity[(row["period"], row["account_code"])] += row["debit"] - row["credit"]
    for (y, m), tb in ((PREV, ds.tb_prev), (CURR, ds.tb_curr)):
        period = f"{y}-{m:02d}"
        for r in tb:
            _require(activity.get((period, r.code), 0) == r.activity, f"GL {period} != TB activity for {r.code}")


def _check_answer_key(ds: "Dataset") -> None:
    gl_ids = {row["je_id"] for row in ds.gl_rows()}
    for err in ds.answer_key["errors"]:
        _require(bool(err["je_ids"]), f"{err['error_id']} has no tagged transaction")
        for je_id in err["je_ids"] + err["related_je_ids"]:
            _require(je_id in gl_ids, f"{err['error_id']} references {je_id}, which is not in the exported GL")
