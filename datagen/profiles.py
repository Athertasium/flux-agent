"""Vendor and customer master data. All names are fictional."""
from __future__ import annotations

import random
from dataclasses import dataclass

from datagen import coa


@dataclass(frozen=True)
class Vendor:
    code: str
    name: str
    home_account: str
    gst_rate: float
    tds_rate: float
    pattern: str  # fixed | accrued | multi | adhoc | supplier
    base_amount: int  # net amount per invoice (INR)
    per_month: int = 1
    jitter: float = 0.0
    day: int = 5
    terms_days: int = 30
    doc_prefix: str = "INV"
    description: str = ""


VENDORS: tuple[Vendor, ...] = (
    Vendor("V001", "Prestige Park Leasing LLP", coa.RENT, 0.18, 0.10, "fixed", 420_000,
           day=1, terms_days=5, doc_prefix="PPL", description="Office rent"),
    Vendor("V002", "Metro Power Distribution Ltd", coa.ELECTRICITY, 0.0, 0.0, "accrued", 85_000,
           jitter=0.08, day=9, terms_days=10, doc_prefix="MPD", description="Electricity charges"),
    Vendor("V003", "AquaServe Facility Mgmt", coa.WATER_MAINT, 0.18, 0.02, "fixed", 40_000,
           jitter=0.03, day=3, doc_prefix="AQS", description="Water & building maintenance"),
    Vendor("V004", "Skyline Telecom Ltd", coa.TELECOM, 0.18, 0.0, "fixed", 32_000,
           jitter=0.05, day=7, terms_days=15, doc_prefix="SKT", description="Internet & phone"),
    Vendor("V005", "CloudStack Software Pvt Ltd", coa.SOFTWARE, 0.18, 0.0, "fixed", 110_000,
           day=2, terms_days=15, doc_prefix="CSS", description="CloudStack subscription"),
    Vendor("V006", "DevSuite Tools Pvt Ltd", coa.SOFTWARE, 0.18, 0.0, "fixed", 45_000,
           day=4, terms_days=15, doc_prefix="DST", description="DevSuite licences"),
    Vendor("V007", "Ledgerly SaaS Pvt Ltd", coa.SOFTWARE, 0.18, 0.0, "fixed", 18_000,
           day=4, terms_days=15, doc_prefix="LGY", description="Accounting software"),
    Vendor("V008", "BrightReach Media Pvt Ltd", coa.ADVERTISING, 0.18, 0.02, "multi", 125_000,
           per_month=2, jitter=0.15, terms_days=30, doc_prefix="BRM", description="Digital ad campaign"),
    Vendor("V009", "Pixel & Pulse Digital LLP", coa.ADVERTISING, 0.18, 0.02, "multi", 120_000,
           per_month=1, jitter=0.10, terms_days=30, doc_prefix="PPD", description="Social media management"),
    Vendor("V010", "Wanderlust Corporate Travels", coa.TRAVEL, 0.05, 0.0, "multi", 22_000,
           per_month=4, jitter=0.35, terms_days=15, doc_prefix="WCT", description="Air tickets & hotel"),
    Vendor("V011", "QuickRide Cabs Pvt Ltd", coa.TRAVEL, 0.05, 0.0, "multi", 4_500,
           per_month=6, jitter=0.30, terms_days=15, doc_prefix="QRC", description="Cab services"),
    Vendor("V012", "Mehta Advisory LLP", coa.PROF_FEES, 0.18, 0.10, "accrued", 250_000,
           day=8, terms_days=15, doc_prefix="MAL", description="Advisory retainer"),
    Vendor("V013", "Kapoor Legal Chambers", coa.LEGAL, 0.0, 0.10, "adhoc", 30_000,
           jitter=0.20, terms_days=30, doc_prefix="KLC", description="Legal retainer"),
    Vendor("V014", "Rao & Iyer Chartered Accountants", coa.AUDIT, 0.18, 0.10, "fixed", 75_000,
           day=10, terms_days=30, doc_prefix="RIC", description="Audit fees - monthly"),
    Vendor("V015", "PaperTrail Stationers", coa.PRINTING, 0.12, 0.0, "multi", 12_000,
           per_month=2, jitter=0.25, terms_days=30, doc_prefix="PTS", description="Stationery"),
    Vendor("V016", "OfficeMart Supplies", coa.OFFICE_SUPPLIES, 0.18, 0.0, "multi", 30_000,
           per_month=2, jitter=0.20, terms_days=30, doc_prefix="OMS", description="Office consumables"),
    Vendor("V017", "TechNova Systems Pvt Ltd", coa.COMPUTERS, 0.18, 0.0, "adhoc", 120_000,
           terms_days=30, doc_prefix="TNS", description="IT hardware"),
    Vendor("V018", "FixIt Facility Services", coa.REPAIRS, 0.18, 0.02, "fixed", 45_000,
           jitter=0.10, day=12, doc_prefix="FFS", description="AMC & repairs"),
    Vendor("V019", "Spice Route Caterers", coa.STAFF_WELFARE, 0.05, 0.0, "fixed", 35_000,
           jitter=0.10, day=28, terms_days=15, doc_prefix="SRC", description="Pantry & catering"),
    Vendor("V020", "Highway Fuels", coa.VEHICLE_RUN, 0.0, 0.0, "fixed", 28_000,
           jitter=0.10, day=27, terms_days=15, doc_prefix="HWF", description="Fuel card"),
    Vendor("V021", "Raj Logistics", coa.FREIGHT_OUT, 0.05, 0.02, "fixed", 0,
           day=28, terms_days=30, doc_prefix="RJL", description="Outbound freight"),
    Vendor("V022", "Sundaram Traders", coa.INVENTORY, 0.18, 0.0, "supplier", 0,
           terms_days=45, doc_prefix="SUN", description="Goods purchased"),
    Vendor("V023", "Apex Components Pvt Ltd", coa.INVENTORY, 0.18, 0.0, "supplier", 0,
           terms_days=45, doc_prefix="APX", description="Goods purchased"),
    Vendor("V024", "Vardhman Industrial Supplies", coa.INVENTORY, 0.18, 0.0, "supplier", 0,
           terms_days=60, doc_prefix="VIS", description="Goods purchased"),
    Vendor("V025", "SecureLife General Insurance", coa.PREPAID_INS, 0.18, 0.0, "adhoc", 0,
           terms_days=0, doc_prefix="SLG", description="Insurance premium"),
    Vendor("V026", "Festive Hampers Co", coa.BUS_PROMO, 0.12, 0.0, "adhoc", 0,
           terms_days=30, doc_prefix="FHC", description="Client gift hampers"),
)

VENDOR_BY_CODE: dict[str, Vendor] = {v.code: v for v in VENDORS}


def vendor(code: str) -> Vendor:
    return VENDOR_BY_CODE[code]


@dataclass(frozen=True)
class Customer:
    code: str
    name: str
    segment: str  # product | service
    avg_invoice: int
    per_month: int
    terms_days: int


_PREFIXES = ("Shree", "Kaveri", "Nilgiri", "Saffron", "Indus", "Ganga", "Vindhya", "Coral",
             "Lotus", "Banyan", "Aravali", "Konark", "Malabar", "Deccan", "Sahyadri", "Narmada",
             "Pinnacle", "Zenith", "Horizon", "Evergreen", "Silverline", "Bluechip", "Northstar",
             "Crescent", "Trident", "Monsoon", "Peacock", "Sunrise", "Tulsi", "Granite")
_SUFFIXES = ("Retail Pvt Ltd", "Enterprises", "Distributors", "Industries Ltd", "Traders",
             "Infotech Pvt Ltd", "Hospitality LLP", "Healthcare Pvt Ltd", "Foods Pvt Ltd",
             "Logistics Ltd", "Textiles", "Pharma Pvt Ltd")


def build_customers(rng: random.Random, n_product: int = 20, n_service: int = 10) -> tuple[Customer, ...]:
    """Customer master varies by seed so each dataset looks different."""
    names = rng.sample(_PREFIXES, n_product + n_service)
    customers = []
    for i, prefix in enumerate(names):
        is_product = i < n_product
        customers.append(Customer(
            code=f"C{i + 1:03d}",
            name=f"{prefix} {rng.choice(_SUFFIXES)}",
            segment="product" if is_product else "service",
            avg_invoice=rng.randrange(40_000, 150_000, 500) if is_product else rng.randrange(60_000, 250_000, 1000),
            per_month=rng.randint(4, 10) if is_product else rng.randint(2, 4),
            terms_days=rng.choice((30, 45, 60)),
        ))
    return tuple(customers)


NEW_CUSTOMER = Customer("C900", "Orion Smart Retail Pvt Ltd", "service", 150_000, 6, 30)
