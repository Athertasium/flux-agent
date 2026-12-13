"""Chart of accounts for the synthetic company (Indian services + trading SME)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Account:
    code: str
    name: str
    type: str  # asset | contra_asset | liability | equity | revenue | expense

    @property
    def statement(self) -> str:
        return "PL" if self.type in ("revenue", "expense") else "BS"


# --- codes referenced by the generator -------------------------------------
CASH = "1000"
BANK = "1010"
AR = "1100"
GST_IN = "1200"
TDS_REC = "1210"
INVENTORY = "1300"
PREPAID = "1400"
PREPAID_INS = "1410"
SEC_DEP = "1420"
COMPUTERS = "1500"
FURNITURE = "1510"
OFFICE_EQ = "1520"
VEHICLES = "1530"
ACC_DEP = "1590"
AP = "2000"
ACCRUED = "2100"
SAL_PAY = "2110"
GST_OUT = "2200"
TDS_PAY = "2210"
PF_PAY = "2220"
PT_PAY = "2240"
BONUS_PROV = "2300"
TERM_LOAN = "2400"
SHARE_CAP = "3000"
RET_EARN = "3100"
PRODUCT_SALES = "4000"
SERVICE_REV = "4100"
COGS = "5000"
SALARIES = "6000"
EMPLOYER_PF = "6010"
STAFF_WELFARE = "6030"
BONUS = "6040"
RENT = "6100"
ELECTRICITY = "6110"
WATER_MAINT = "6120"
TELECOM = "6200"
SOFTWARE = "6210"
ADVERTISING = "6300"
BUS_PROMO = "6310"
TRAVEL = "6400"
VEHICLE_RUN = "6410"
PROF_FEES = "6500"
LEGAL = "6510"
AUDIT = "6520"
PRINTING = "6600"
OFFICE_SUPPLIES = "6610"
REPAIRS = "6700"
INSURANCE = "6800"
DEPRECIATION = "6900"
BANK_CHG = "6950"
INTEREST = "7000"
FREIGHT_OUT = "7100"
MISC = "7200"

_RAW: tuple[tuple[str, str, str], ...] = (
    (CASH, "Cash in Hand", "asset"),
    (BANK, "Bank - Current Account", "asset"),
    (AR, "Trade Receivables", "asset"),
    (GST_IN, "GST Input Tax Credit", "asset"),
    (TDS_REC, "TDS Receivable", "asset"),
    (INVENTORY, "Inventory - Traded Goods", "asset"),
    (PREPAID, "Prepaid Expenses", "asset"),
    (PREPAID_INS, "Prepaid Insurance", "asset"),
    (SEC_DEP, "Security Deposits", "asset"),
    ("1600", "Advances to Suppliers", "asset"),
    (COMPUTERS, "Computers & IT Equipment", "asset"),
    (FURNITURE, "Furniture & Fixtures", "asset"),
    (OFFICE_EQ, "Office Equipment", "asset"),
    (VEHICLES, "Vehicles", "asset"),
    (ACC_DEP, "Accumulated Depreciation", "contra_asset"),
    (AP, "Trade Payables", "liability"),
    (ACCRUED, "Accrued Expenses", "liability"),
    (SAL_PAY, "Salary Payable", "liability"),
    (GST_OUT, "GST Output Liability", "liability"),
    (TDS_PAY, "TDS Payable", "liability"),
    (PF_PAY, "PF Payable", "liability"),
    ("2230", "ESI Payable", "liability"),
    (PT_PAY, "Professional Tax Payable", "liability"),
    (BONUS_PROV, "Provision for Bonus", "liability"),
    (TERM_LOAN, "Term Loan - Bank", "liability"),
    ("2500", "Advances from Customers", "liability"),
    (SHARE_CAP, "Share Capital", "equity"),
    (RET_EARN, "Retained Earnings", "equity"),
    (PRODUCT_SALES, "Revenue - Product Sales", "revenue"),
    (SERVICE_REV, "Revenue - Services", "revenue"),
    ("4200", "Other Income", "revenue"),
    ("4300", "Interest Income", "revenue"),
    (COGS, "Cost of Goods Sold", "expense"),
    ("5100", "Freight Inward", "expense"),
    (SALARIES, "Salaries & Wages", "expense"),
    (EMPLOYER_PF, "Employer PF Contribution", "expense"),
    ("6020", "Employer ESI Contribution", "expense"),
    (STAFF_WELFARE, "Staff Welfare", "expense"),
    (BONUS, "Bonus", "expense"),
    (RENT, "Rent", "expense"),
    (ELECTRICITY, "Electricity", "expense"),
    (WATER_MAINT, "Water & Building Maintenance", "expense"),
    (TELECOM, "Telephone & Internet", "expense"),
    (SOFTWARE, "Software Subscriptions", "expense"),
    (ADVERTISING, "Advertising & Marketing", "expense"),
    (BUS_PROMO, "Business Promotion", "expense"),
    (TRAVEL, "Travel & Conveyance", "expense"),
    (VEHICLE_RUN, "Vehicle Running", "expense"),
    (PROF_FEES, "Professional & Consulting Fees", "expense"),
    (LEGAL, "Legal Fees", "expense"),
    (AUDIT, "Audit Fees", "expense"),
    (PRINTING, "Printing & Stationery", "expense"),
    (OFFICE_SUPPLIES, "Office Supplies", "expense"),
    (REPAIRS, "Repairs & Maintenance", "expense"),
    (INSURANCE, "Insurance", "expense"),
    (DEPRECIATION, "Depreciation", "expense"),
    (BANK_CHG, "Bank Charges", "expense"),
    (INTEREST, "Interest on Term Loan", "expense"),
    (FREIGHT_OUT, "Freight Outward", "expense"),
    (MISC, "Miscellaneous Expenses", "expense"),
)

ACCOUNTS: tuple[Account, ...] = tuple(Account(*row) for row in _RAW)
BY_CODE: dict[str, Account] = {a.code: a for a in ACCOUNTS}

# Control accounts: an error's "primary" accounts exclude these.
CONTROL_ACCOUNTS = frozenset({BANK, AR, AP, GST_IN, GST_OUT, TDS_PAY, TDS_REC})
