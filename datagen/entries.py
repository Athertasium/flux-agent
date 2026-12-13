"""Builders for the standard document types (vendor bills, sales invoices, payments)."""
from __future__ import annotations

from datetime import date, timedelta

from datagen import coa
from datagen.ledger import JE, Ctx, Line, cr, dr, in_window
from datagen.profiles import Customer, Vendor

SERVICE_TDS_RATE = 0.10
SALES_GST_RATE = 0.18


def invoice_lines(v: Vendor, net: int, account: str | None = None) -> tuple[Line, ...]:
    gst = round(net * v.gst_rate)
    tds = round(net * v.tds_rate)
    lines = [dr(account or v.home_account, net)]
    if gst:
        lines.append(dr(coa.GST_IN, gst))
    if tds:
        lines.append(cr(coa.TDS_PAY, tds))
    lines.append(cr(coa.AP, net + gst - tds))
    return tuple(lines)


def vendor_invoice(ctx: Ctx, v: Vendor, posting: date, net: int, narration: str, *,
                   account: str | None = None, tags: tuple[str, ...] = (),
                   doc_no: str | None = None) -> JE:
    doc = doc_no or ctx.doc(v.doc_prefix)
    return JE(posting_date=posting, source="AP", lines=invoice_lines(v, net, account),
              counterparty=v.name, doc_no=doc, doc_date=posting, narration=narration,
              tags=tags, key=f"inv:{doc}")


def vendor_payment(ctx: Ctx, v: Vendor, invoice: JE) -> JE | None:
    """Payment on (doc date + terms + slippage); None if it falls after the window."""
    pay_date = invoice.posting_date + timedelta(days=v.terms_days + ctx.rng.randint(-3, 7))
    pay_date = max(pay_date, invoice.posting_date)
    if not in_window(pay_date):
        return None
    amount = -invoice.amount_on(coa.AP)
    return JE(posting_date=pay_date, source="BANK", lines=(dr(coa.AP, amount), cr(coa.BANK, amount)),
              counterparty=v.name, doc_no=invoice.doc_no, doc_date=pay_date,
              narration=ctx.narr(f"NEFT payment to {v.name} against {invoice.doc_no}",
                                 f"Paid {v.name}", "NEFT"),
              key=f"pay:{invoice.doc_no}")


def bill(ctx: Ctx, v: Vendor, posting: date, net: int, narration: str, *,
         account: str | None = None, tags: tuple[str, ...] = ()) -> list[JE]:
    """Vendor invoice plus its payment, if the payment lands inside the window."""
    inv = vendor_invoice(ctx, v, posting, net, narration, account=account, tags=tags)
    pay = vendor_payment(ctx, v, inv)
    return [inv] + ([pay] if pay else [])


def sales_invoice(ctx: Ctx, c: Customer, posting: date, net: int, tags: tuple[str, ...] = ()) -> list[JE]:
    revenue = coa.PRODUCT_SALES if c.segment == "product" else coa.SERVICE_REV
    gst = round(net * SALES_GST_RATE)
    doc = ctx.doc("SI", width=5)
    what = "Goods sold" if c.segment == "product" else "Services rendered"
    inv = JE(posting_date=posting, source="AR",
             lines=(dr(coa.AR, net + gst), cr(revenue, net), cr(coa.GST_OUT, gst)),
             counterparty=c.name, doc_no=doc, doc_date=posting,
             narration=ctx.narr(f"{what} to {c.name} vide {doc}", f"{what} - {c.name}", c.name),
             tags=tags, key=f"si:{doc}")
    receipt_date = posting + timedelta(days=c.terms_days + ctx.rng.randint(-5, 15))
    if not in_window(receipt_date):
        return [inv]
    tds = round(net * SERVICE_TDS_RATE) if c.segment == "service" else 0
    lines = [dr(coa.BANK, net + gst - tds)] + ([dr(coa.TDS_REC, tds)] if tds else []) + [cr(coa.AR, net + gst)]
    rcpt = JE(posting_date=receipt_date, source="BANK", lines=tuple(lines), counterparty=c.name,
              doc_no=doc, doc_date=receipt_date,
              narration=ctx.narr(f"Receipt from {c.name} against {doc}", f"Rcpt {c.name}", "NEFT IN"),
              key=f"rcpt:{doc}")
    return [inv, rcpt]
