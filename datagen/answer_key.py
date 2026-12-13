"""Build the hidden answer key used to score the agent."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Sequence

from core.flux import ABS_THRESHOLD, PCT_THRESHOLD, FluxRow
from datagen.business_changes import CHANGES
from datagen import coa
from datagen.coa import BY_CODE, CONTROL_ACCOUNTS
from datagen.errors_a import PlantedError
from datagen.ledger import CURR, GL_START, JE, PREV, Line


def _entry(lines: Sequence[Line]) -> list[dict[str, Any]]:
    return [{"account_code": ln.account, "account_name": BY_CODE[ln.account].name, "debit": ln.debit,
             "credit": ln.credit} for ln in lines]


KNOCK_ON_ACCOUNTS = CONTROL_ACCOUNTS | {coa.SAL_PAY, coa.PF_PAY, coa.PT_PAY, coa.INVENTORY, coa.ACCRUED,
                                        coa.PREPAID}


def expected_label(code: str, error_ids: list[str], change_ids: list[str]) -> str:
    """What a correct agent should call this flagged account."""
    if error_ids and change_ids:
        return "mixed"
    if error_ids:
        return "booking_error"
    if change_ids:
        return "business_change"
    return "knock_on" if code in KNOCK_ON_ACCOUNTS else "normal_volatility"


def _ids_by_tag(ledger: Sequence[tuple[str, JE]]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for je_id, je in ledger:
        for tag in je.tags:
            out[tag].append(je_id)
    return out


def build_answer_key(seed: int, difficulty: str, ledger: Sequence[tuple[str, JE]],
                     errors: Sequence[PlantedError], flux: Sequence[FluxRow]) -> dict[str, Any]:
    ids = _ids_by_tag(ledger)
    flagged = {f.code for f in flux if f.flagged}
    error_rows = [{
        "error_id": e.error_id, "type": e.type, "description": e.description,
        "je_ids": ids.get(e.error_id, []), "related_je_ids": ids.get(f"{e.error_id}:related", []),
        "accounts": list(e.accounts), "amount": e.amount, "correct_entry": _entry(e.correct_entry),
        "in_flux_scope": bool(flagged & set(e.accounts)),  # sits in a flagged account
        "material_alone": e.amount >= ABS_THRESHOLD,  # big enough to breach the abs threshold by itself
    } for e in errors]
    change_rows = [{
        "change_id": c.id, "type": c.type, "description": c.description, "accounts": list(c.accounts),
        "je_ids": ids.get(c.id, []), "flagged_accounts": sorted(flagged & set(c.accounts)),
    } for c in CHANGES]
    flags = []
    for f in (x for x in flux if x.flagged):
        error_ids = [e.error_id for e in errors if f.code in e.accounts]
        change_ids = [c.id for c in CHANGES if f.code in c.accounts]
        flags.append({
            "account_code": f.code, "account_name": f.name, "statement": f.statement, "prev": f.prev,
            "curr": f.curr, "delta": f.delta, "pct": None if f.pct is None else round(f.pct, 4),
            "error_ids": error_ids, "change_ids": change_ids,
            "expected_label": expected_label(f.code, error_ids, change_ids),
        })
    lines_per_period = Counter(je.posting_date.strftime("%Y-%m") for _, je in ledger
                               for _ in je.lines if je.posting_date >= GL_START)
    return {
        "meta": {"seed": seed, "difficulty": difficulty, "prev_period": "%d-%02d" % PREV,
                 "curr_period": "%d-%02d" % CURR, "pct_threshold": PCT_THRESHOLD, "abs_threshold": ABS_THRESHOLD,
                 "sign_convention": "debit positive, credit negative",
                 "flux_basis": "PL accounts: period activity; BS accounts: closing balance"},
        "errors": error_rows,
        "business_changes": change_rows,
        "flux_flags": flags,
        "summary": {
            "errors_planted": len(error_rows),
            "errors_in_flux_scope": sum(r["in_flux_scope"] for r in error_rows),
            "accounts_flagged": len(flags),
            "flags_by_expected_label": dict(sorted(Counter(f["expected_label"] for f in flags).items())),
            "normal_volatility_flags": [f["account_code"] for f in flags
                                        if f["expected_label"] == "normal_volatility"],
            "gl_lines_per_period": dict(sorted(lines_per_period.items())),
        },
    }
