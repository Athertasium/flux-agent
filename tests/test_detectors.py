"""Milestone 3: detectors on small hand-built ledgers (one positive and one negative case each)."""
from __future__ import annotations

from datetime import date

import pytest

from core.findings import EntryLine, Finding, net_of
from core.loader import CloseData, GLLine, VendorRow
from core.tb import TBRow
from detectors import run_all
from detectors.accruals import detect_unreversed_accruals
from detectors.duplicates import detect_duplicates, normalise_doc
from detectors.index import build_index
from detectors.misclassification import detect_misclassification
from detectors.transposition import adjacent_swaps, detect_transpositions
from detectors.wrong_period import detect_wrong_period, service_month

ACCOUNTS = {"6100": ("Rent", "expense"), "1400": ("Prepaid Expenses", "asset"),
            "2100": ("Accrued Expenses", "liability"), "2000": ("Trade Payables", "liability"),
            "1200": ("GST Input Tax Credit", "asset"), "2210": ("TDS Payable", "liability"),
            "6610": ("Office Supplies", "expense"), "1500": ("Computers & IT Equipment", "asset"),
            "6500": ("Professional Fees", "expense"), "6520": ("Audit Fees", "expense")}
VENDORS = (VendorRow("V1", "Landlord LLP", "6100", 0.18, 0.10, 5),
           VendorRow("V2", "Laptop Co", "1500", 0.18, 0.0, 30),
           VendorRow("V3", "Auditors", "6520", 0.18, 0.10, 30),
           VendorRow("V4", "Advisors", "6500", 0.18, 0.10, 15))


def bill(je: str, d: date, vendor: str, doc: str, net: int, account: str, narration: str = "",
         gst: float = 0.18, tds: float = 0.10) -> tuple:
    g, t = round(net * gst), round(net * tds)
    lines = [(account, net), ("1200", g), ("2210", -t), ("2000", -(net + g - t))]
    return (je, d, "AP", vendor, doc, narration, [ln for ln in lines if ln[1]])


def journal(je: str, d: date, lines: list[tuple[str, int]], narration: str = "") -> tuple:
    return (je, d, "JOURNAL", "", "", narration, lines)


def close(*journals: tuple) -> CloseData:
    gl = []
    for je, d, source, cp, doc, narration, lines in journals:
        for n, (acct, net) in enumerate(lines, start=1):
            gl.append(GLLine(je, f"{je}-L{n}", d, d.strftime("%Y-%m"), source, acct, ACCOUNTS[acct][0],
                             max(net, 0), max(-net, 0), cp, doc, d, narration))
    tb = tuple(TBRow(c, n, t, "PL" if t == "expense" else "BS", 0, 0, 0) for c, (n, t) in ACCOUNTS.items())
    return CloseData("2026-10", "2026-11", tb, tb, tuple(gl), VENDORS)


OCT, NOV = date(2026, 10, 5), date(2026, 11, 5)


# --- helpers ----------------------------------------------------------------
@pytest.mark.unit
@pytest.mark.parametrize("doc", ["BRM/26-27/0015", "brm/26-27/0015", "BRM-26-27-0015", "BRM/0015"])
def test_normalise_doc(doc: str) -> None:
    assert normalise_doc(doc) == "brm15"


@pytest.mark.unit
@pytest.mark.parametrize("text,month", [("Office rent for Dec-2026", "2026-12"), ("Rent Dec-26", "2026-12"),
                                        ("Electricity charges for Oct-2026", "2026-10"),
                                        ("CloudStack subscription", None), ("December 2026 retainer", "2026-12")])
def test_service_month(text: str, month: str | None) -> None:
    assert service_month(text) == month


@pytest.mark.unit
def test_adjacent_swaps() -> None:
    assert 57_000 in adjacent_swaps(75_000) and 75_000 in adjacent_swaps(57_000)
    assert adjacent_swaps(5_555) == []


@pytest.mark.unit
def test_finding_rejects_unbalanced_entry_and_unknown_type() -> None:
    with pytest.raises(ValueError, match="balance"):
        Finding("duplicate", ("J",), ("6100",), 1, 0.5, "", (EntryLine("6100", debit=1),), "t")
    with pytest.raises(ValueError, match="unknown error type"):
        Finding("fraud", ("J",), ("6100",), 1, 0.5, "", (), "t")


# --- detectors --------------------------------------------------------------
@pytest.mark.unit
def test_duplicate_same_invoice_number_is_reversed() -> None:
    data = close(bill("A", NOV, "Landlord LLP", "LL/26-27/0007", 420_000, "6100"),
                 bill("B", date(2026, 11, 9), "Landlord LLP", "ll-26-27-0007", 420_000, "6100"))
    (f,) = detect_duplicates(build_index(data))
    assert (f.je_ids, f.related_je_ids, f.confidence) == (("B",), ("A",), 0.95)
    assert net_of(f.proposed_entry) == {"6100": -420_000, "1200": -75_600, "2210": 42_000, "2000": 453_600}


@pytest.mark.unit
def test_small_same_amount_bills_are_not_duplicates() -> None:
    data = close(bill("A", NOV, "Landlord LLP", "X1", 5_080, "6100"),
                 bill("B", date(2026, 11, 7), "Landlord LLP", "X2", 5_080, "6100"))
    assert detect_duplicates(build_index(data)) == []


@pytest.mark.unit
def test_wrong_period_from_narration_moves_to_prepaid() -> None:
    data = close(bill("A", OCT, "Landlord LLP", "L1", 420_000, "6100", "Rent Oct-26"),
                 bill("B", NOV, "Landlord LLP", "L2", 420_000, "6100", "Rent Nov-26"),
                 bill("C", date(2026, 11, 26), "Landlord LLP", "L3", 420_000, "6100", "Rent Dec-26"))
    (f,) = detect_wrong_period(build_index(data))
    assert f.je_ids == ("C",) and f.confidence == 0.90
    assert net_of(f.proposed_entry) == {"1400": 420_000, "6100": -420_000}


@pytest.mark.unit
def test_wrong_period_from_billing_pattern_without_narration() -> None:
    data = close(bill("A", OCT, "Landlord LLP", "L1", 420_000, "6100"),
                 bill("B", NOV, "Landlord LLP", "L2", 420_000, "6100"),
                 bill("C", date(2026, 11, 26), "Landlord LLP", "L3", 420_000, "6100"))
    (f,) = detect_wrong_period(build_index(data))
    assert (f.je_ids, f.confidence, f.related_je_ids) == (("C",), 0.70, ("B",))


@pytest.mark.unit
def test_last_months_bill_posted_late_is_not_wrong_period() -> None:
    data = close(bill("A", NOV, "Advisors", "M1", 250_000, "6500", "Advisory retainer for Oct-2026"))
    assert detect_wrong_period(build_index(data)) == []


@pytest.mark.unit
def test_misclassification_reclasses_to_vendor_default() -> None:
    data = close(bill("A", NOV, "Laptop Co", "T1", 350_000, "6610", "6x laptops for new joiners", tds=0.0))
    (f,) = detect_misclassification(build_index(data))
    assert f.confidence == 0.95 and set(f.accounts) == {"1500", "6610"}
    assert net_of(f.proposed_entry) == {"1500": 350_000, "6610": -350_000}
    assert detect_misclassification(build_index(close(bill("A", NOV, "Laptop Co", "T1", 1, "1500")))) == []


@pytest.mark.unit
def test_unreversed_accrual_is_found_and_reversed_one_is_not() -> None:
    accrual = journal("ACC", date(2026, 10, 31), [("6500", 250_000), ("2100", -250_000)])
    reversal = journal("REV", date(2026, 11, 2), [("2100", 250_000), ("6500", -250_000)])
    invoice = bill("INV", date(2026, 11, 8), "Advisors", "M1", 250_000, "6500")
    (f,) = detect_unreversed_accruals(build_index(close(accrual, invoice)))
    assert (f.je_ids, f.confidence, f.related_je_ids) == (("ACC",), 0.90, ("INV",))
    assert net_of(f.proposed_entry) == {"2100": 250_000, "6500": -250_000}
    assert detect_unreversed_accruals(build_index(close(accrual, reversal, invoice))) == []


@pytest.mark.unit
def test_transposition_needs_a_fixed_amount_vendor() -> None:
    history = [bill(f"H{i}", date(2026, 10, 2 + i), "Auditors", f"R{i}", 75_000, "6520") for i in range(2)]
    keyed = bill("K", NOV, "Auditors", "R9", 57_000, "6520")
    (f,) = detect_transpositions(build_index(close(*history, keyed)))
    assert f.je_ids == ("K",) and f.amount == 18_000
    # correction = bill at 75,000 minus bill at 57,000, tax lines included
    assert net_of(f.proposed_entry) == {"6520": 18_000, "1200": 3_240, "2210": -1_800, "2000": -19_440}
    one_off = close(history[0], keyed)  # only one past bill at 75,000: not enough to call it usual
    assert detect_transpositions(build_index(one_off)) == []


@pytest.mark.unit
def test_run_all_keeps_one_finding_per_journal() -> None:
    data = close(bill("A", NOV, "Landlord LLP", "L1", 420_000, "6100"),
                 bill("B", date(2026, 11, 9), "Landlord LLP", "L1", 420_000, "6610"))  # dup AND wrong account
    findings = run_all(build_index(data))
    assert [(f.je_ids, f.type) for f in findings if f.je_ids == ("B",)] == [(("B",), "duplicate")]
