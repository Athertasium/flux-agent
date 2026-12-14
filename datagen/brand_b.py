"""Generator B's look: other vendor and customer names, other document numbering (milestone 7).

The clean ledger is built by the shared baseline, then rebranded here before planter B injects errors, so
nothing in a B dataset carries A's names or A's "PRE/26-27/0001" document format. Amounts, accounts and
tax rates are unchanged: B tests whether the detectors and the agent rely on A's surface, not the books.
"""
from __future__ import annotations

import random
import re
from dataclasses import replace
from typing import Sequence

from datagen.ledger import JE
from datagen.profiles import NEW_CUSTOMER, VENDORS, Customer, Vendor

# code -> (name, document prefix, description); descriptions change only where they carry a brand
_B: dict[str, tuple[str, str, str]] = {
    "V001": ("Lakeshore Realty Holdings", "LRH", ""), "V002": ("Western Grid Electric Co", "WGE", ""),
    "V003": ("PureFlow Building Services", "PFB", ""), "V004": ("NetLink Communications", "NLC", ""),
    "V005": ("Nimbus Cloud Systems Pvt Ltd", "NCS", "Nimbus cloud seats"),
    "V006": ("CodeForge Labs Pvt Ltd", "CFL", "CodeForge licences"),
    "V007": ("BooksRight Software", "BRS", ""), "V008": ("Clickstorm Adworks Pvt Ltd", "CSA", ""),
    "V009": ("Hashtag Hive Media LLP", "HHM", ""), "V010": ("Jetset Business Travel", "JBT", ""),
    "V011": ("MetroWheels Taxi Co", "MWT", ""), "V012": ("Bhatia & Sen Consulting", "BSC", ""),
    "V013": ("Desai Law Associates", "DLA", ""), "V014": ("Kulkarni Joshi & Co LLP", "KJC", ""),
    "V015": ("InkWell Office Paper", "IWP", ""), "V016": ("DeskPro Essentials", "DPE", ""),
    "V017": ("Quantum Devices India", "QDI", ""), "V018": ("SwiftFix Maintenance", "SFM", ""),
    "V019": ("Tiffin Box Kitchens", "TBK", ""), "V020": ("Roadstar Fuel Services", "RFS", ""),
    "V021": ("Expressway Cargo Movers", "ECM", ""), "V022": ("Shanti Wholesale Mart", "SWM", ""),
    "V023": ("Precision Parts Co", "PPC", ""), "V024": ("Bharat Industrial Depot", "BID", ""),
    "V025": ("ShieldPlus Insurance Ltd", "SPI", ""), "V026": ("Celebration Gifting Studio", "CGS", ""),
}
_OWN_PREFIXES = {"JV": "JNL", "SI": "TAX", "BP": "PMT", "PR": "PAY", "EC": "CLM", "OB": "OPN"}
NEW_CUSTOMER_B = replace(NEW_CUSTOMER, name="Vega Omni Stores Pvt Ltd")

VENDORS_B: tuple[Vendor, ...] = tuple(
    replace(v, name=_B[v.code][0], doc_prefix=_B[v.code][1], description=_B[v.code][2] or v.description)
    for v in VENDORS)
VENDOR_B_BY_CODE = {v.code: v for v in VENDORS_B}

_NAMES = {a.name: b.name for a, b in zip(VENDORS, VENDORS_B)} | {NEW_CUSTOMER.name: NEW_CUSTOMER_B.name}
_WORDS = {a.description: b.description for a, b in zip(VENDORS, VENDORS_B) if a.description != b.description}
_WORDS |= {"CloudStack": "Nimbus", "Orion Smart Retail": "Vega Omni Stores", "SecureLife": "ShieldPlus"}
_PREFIXES = {a.doc_prefix: b.doc_prefix for a, b in zip(VENDORS, VENDORS_B)} | _OWN_PREFIXES
_DOC = re.compile(r"^(?P<p>[A-Z]+)/26-27(?:/(?P<n>\d+))?$")
_DOC_IN_TEXT = re.compile(r"\b[A-Z]+/26-27(?:/\d+)?\b")

_FIRST = ("Ashoka", "Chola", "Kalinga", "Magadh", "Vijaya", "Hampi", "Sindhu", "Kaveri", "Thar", "Doaba",
          "Mandovi", "Sabari", "Godavari", "Tapti", "Mahanadi", "Chambal", "Palar", "Krishna", "Betwa", "Ken",
          "Pennar", "Indravati", "Teesta", "Subansiri", "Barak", "Luni", "Jhelum", "Ravi", "Beas", "Sutlej")
_LAST = ("Mart Pvt Ltd", "Group", "Wholesale", "Agencies", "Corp Ltd", "Tech Pvt Ltd", "Hotels LLP",
         "Clinics Pvt Ltd", "Kitchens Pvt Ltd", "Freight Ltd", "Fabrics", "Labs Pvt Ltd")


def vendor_b(code: str) -> Vendor:
    return VENDOR_B_BY_CODE[code]


def build_customers_b(rng: random.Random, n_product: int = 20, n_service: int = 10) -> tuple[Customer, ...]:
    """Same shape as A's customer master, drawn from other name pools and other amount bands."""
    out = []
    for i, first in enumerate(rng.sample(_FIRST, n_product + n_service)):
        product = i < n_product
        out.append(Customer(f"K{i + 1:03d}", f"{first} {rng.choice(_LAST)}", "product" if product else "service",
                            rng.randrange(45_000, 140_000, 250) if product else rng.randrange(70_000, 230_000, 500),
                            rng.randint(4, 9) if product else rng.randint(2, 4), rng.choice((30, 45, 60, 90))))
    return tuple(out)


def doc_b(doc: str) -> str:
    """PPL/26-27/0001 -> LRH-00001 (B numbers with five digits and a hyphen)."""
    m = _DOC.match(doc)
    if not m:
        return doc
    prefix = _PREFIXES.get(m.group("p"), m.group("p"))
    return f"{prefix}-{int(m.group('n')):05d}" if m.group("n") else f"{prefix}-FY27"


def _text(s: str) -> str:
    for old, new in (*_NAMES.items(), *_WORDS.items()):
        s = s.replace(old, new)
    return _DOC_IN_TEXT.sub(lambda m: doc_b(m.group()), s)


def _key(key: str) -> str:
    kind, _, rest = key.partition(":")
    return f"{kind}:{doc_b(rest)}" if kind in ("inv", "pay") else key


def rebrand(ledger: Sequence[JE]) -> tuple[JE, ...]:
    return tuple(replace(je, counterparty=_NAMES.get(je.counterparty, je.counterparty), doc_no=doc_b(je.doc_no),
                         narration=_text(je.narration), key=_key(je.key)) for je in ledger)


def rebrand_text(s: str) -> str:
    return _text(s)
