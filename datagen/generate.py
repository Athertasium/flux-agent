"""Generate one synthetic close dataset: GL detail, two TBs and a hidden answer key.

Usage:  python -m datagen.generate --seed 42 --difficulty medium [--generator A|B] --out data/
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.flux import FluxRow, screen
from core.tb import TBRow, apply_entry
from datagen.trial_balance import build_tb
from datagen.answer_key import build_answer_key
from datagen.clean import build_clean_ledger
from datagen.coa import BY_CODE
from datagen import errors_a, errors_b
from datagen.brand_b import VENDORS_B, build_customers_b, rebrand, rebrand_text
from datagen.errors_a import PlantedError
from datagen.integrity import check_dataset
from datagen.ledger import CURR, GL_START, JE, PREV, Ctx
from datagen.profiles import VENDORS, Vendor, build_customers

STYLE = {"easy": "full", "medium": "short", "hard": "minimal"}
GENERATORS = ("A", "B")  # B is the held-out test set: other names, documents and error templates
SOURCE_ORDER = {"OPENING": 0, "AR": 1, "AP": 2, "EXP": 3, "BANK": 4, "PAYROLL": 5, "JOURNAL": 6}
GL_FIELDS = ("je_id", "line_id", "posting_date", "period", "source", "account_code", "account_name", "debit",
             "credit", "counterparty", "doc_no", "doc_date", "narration")


@dataclass(frozen=True)
class Dataset:
    seed: int
    difficulty: str
    clean_ledger: tuple[JE, ...]
    ledger: tuple[tuple[str, JE], ...]  # (je_id, entry), sorted
    errors: tuple[PlantedError, ...]
    tb_prev: tuple[TBRow, ...]
    tb_curr: tuple[TBRow, ...]
    tb_curr_corrected: tuple[TBRow, ...]
    flux: tuple[FluxRow, ...]
    answer_key: dict[str, Any]
    generator: str = "A"
    vendors: tuple[Vendor, ...] = VENDORS

    def gl_rows(self) -> list[dict[str, Any]]:
        rows = []
        for je_id, je in self.ledger:
            if je.posting_date < GL_START:
                continue
            for n, ln in enumerate(je.lines, start=1):
                rows.append({"je_id": je_id, "line_id": f"{je_id}-L{n}", "posting_date": je.posting_date.isoformat(),
                             "period": je.posting_date.strftime("%Y-%m"), "source": je.source,
                             "account_code": ln.account, "account_name": BY_CODE[ln.account].name,
                             "debit": ln.debit, "credit": ln.credit, "counterparty": je.counterparty,
                             "doc_no": je.doc_no, "doc_date": je.doc_date.isoformat() if je.doc_date else "",
                             "narration": je.narration})
        return rows


def assign_ids(ledger: tuple[JE, ...], seed: int) -> tuple[tuple[str, JE], ...]:
    """Chronological IDs with a seeded tiebreak, so planted entries don't cluster at the end."""
    rng = random.Random(f"{seed}-ids")
    keyed = sorted(((je.posting_date, SOURCE_ORDER[je.source], rng.random()), je) for je in ledger)
    return tuple((f"JE-{n:06d}", je) for n, (_, je) in enumerate(keyed, start=1))


def _clean_and_planter(seed: int, difficulty: str, generator: str) -> tuple[tuple[JE, ...], Any, tuple[Vendor, ...]]:
    base_ctx = Ctx(random.Random(f"{seed}-base"), STYLE[difficulty])
    rng = random.Random(f"{seed}-customers")
    if generator == "A":
        return build_clean_ledger(base_ctx, build_customers(rng)), errors_a.inject_errors, VENDORS
    return rebrand(build_clean_ledger(base_ctx, build_customers_b(rng))), errors_b.inject_errors, VENDORS_B


def generate(seed: int, difficulty: str = "medium", generator: str = "A") -> Dataset:
    if difficulty not in STYLE:
        raise ValueError(f"difficulty must be one of {sorted(STYLE)}, got {difficulty!r}")
    if generator not in GENERATORS:
        raise ValueError(f"generator must be one of {GENERATORS}, got {generator!r}")
    clean, inject, vendors = _clean_and_planter(seed, difficulty, generator)
    erroneous, errors = inject(clean, Ctx(random.Random(f"{seed}-errors"), STYLE[difficulty]), difficulty)
    ledger = assign_ids(erroneous, seed)
    entries = [je for _, je in ledger]
    tb_prev, tb_curr = build_tb(entries, *PREV), build_tb(entries, *CURR)
    corrected = tb_curr
    for err in errors:
        corrected = apply_entry(corrected, err.correct_entry)
    flux = screen(tb_prev, tb_curr)
    key = build_answer_key(seed, difficulty, ledger, errors, flux)
    key["meta"]["generator"] = generator
    if generator == "B":
        key["business_changes"] = [{**c, "description": rebrand_text(c["description"])}
                                   for c in key["business_changes"]]
    dataset = Dataset(seed, difficulty, clean, ledger, errors, tb_prev, tb_curr, corrected, flux, key, generator,
                      vendors)
    check_dataset(dataset)
    return dataset


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: tuple[str, ...] | None = None) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields or rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write(dataset: Dataset, out_dir: Path) -> Path:
    """Agent inputs go in the folder; the answer key goes in a separate `_answers` subfolder."""
    suffix = "" if dataset.generator == "A" else f"_{dataset.generator}"
    folder = out_dir / f"seed{dataset.seed}_{dataset.difficulty}{suffix}"
    answers = folder / "_answers"
    answers.mkdir(parents=True, exist_ok=True)
    _write_csv(folder / "gl.csv", dataset.gl_rows(), GL_FIELDS)
    _write_csv(folder / "tb_prev.csv", [r.as_dict() for r in dataset.tb_prev])
    _write_csv(folder / "tb_curr.csv", [r.as_dict() for r in dataset.tb_curr])
    _write_csv(folder / "vendors.csv", [{"vendor_code": v.code, "vendor_name": v.name,
                                         "default_gl_account": v.home_account, "gst_rate": v.gst_rate,
                                         "tds_rate": v.tds_rate, "payment_terms_days": v.terms_days}
                                        for v in dataset.vendors])
    _write_csv(answers / "tb_curr_corrected.csv", [r.as_dict() for r in dataset.tb_curr_corrected])
    (answers / "answer_key.json").write_text(json.dumps(dataset.answer_key, indent=2), encoding="utf-8")
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic month-end close dataset.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--difficulty", choices=sorted(STYLE), default="medium")
    parser.add_argument("--generator", choices=GENERATORS, default="A")
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    dataset = generate(args.seed, args.difficulty, args.generator)
    folder = write(dataset, args.out)
    print(f"Wrote {folder}\n{json.dumps(dataset.answer_key['summary'], indent=2)}")


if __name__ == "__main__":
    main()
