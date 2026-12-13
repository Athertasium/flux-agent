"""Sales invoices, customer receipts, COGS and outbound freight."""
from __future__ import annotations

from datagen import coa
from datagen.entries import bill, sales_invoice
from datagen.ledger import JE, Ctx, cr, dr, month_end, month_label
from datagen.profiles import Customer, vendor
from datagen.scenario import Scenario

COGS_RATIO = (0.61, 0.63)
FREIGHT_RATIO = 0.012


def sales_month(ctx: Ctx, y: int, m: int, customers: tuple[Customer, ...],
                scenario: Scenario) -> tuple[list[JE], int]:
    """Returns the month's sales/receipt entries and net product revenue."""
    entries: list[JE] = []
    product_net = 0
    scale = scenario.scale_for((y, m))
    for c in customers:
        n = max(1, c.per_month + ctx.rng.randint(-1, 1))
        is_product = c.segment == "product"
        tags = scenario.tag("product_sales", (y, m)) if is_product else ()
        for _ in range(n):
            net = int(round(ctx.jitter(c.avg_invoice, 0.30) * (scale if is_product else 1.0), -1))
            entries.extend(sales_invoice(ctx, c, ctx.rand_day(y, m), net, tags))
            product_net += net if is_product else 0
    return entries, product_net


def cogs_and_purchases(ctx: Ctx, y: int, m: int, product_net: int, scenario: Scenario) -> list[JE]:
    """Month-end COGS relief plus supplier purchases that roughly replenish stock."""
    cogs = int(round(product_net * ctx.rng.uniform(*COGS_RATIO), -2))
    label = month_label(y, m)
    entries: list[JE] = [JE(
        posting_date=month_end(y, m), source="JOURNAL",
        lines=(dr(coa.COGS, cogs), cr(coa.INVENTORY, cogs)),
        doc_no=ctx.doc("JV"), doc_date=month_end(y, m),
        narration=ctx.narr(f"Cost of goods sold for {label} (inventory relief)", f"COGS {label}", "COGS"),
        tags=scenario.tag("cogs", (y, m)), key=f"cogs:{y}-{m:02d}")]
    suppliers = [vendor(c) for c in ("V022", "V023", "V024")]
    n_invoices = 9
    for i in range(n_invoices):
        sup = suppliers[i % len(suppliers)]
        net = int(round(cogs / n_invoices * ctx.rng.uniform(0.8, 1.2), -2))
        entries.extend(bill(ctx, sup, ctx.rand_day(y, m, hi=27), net,
                            ctx.narr(f"Purchase of trading goods from {sup.name}", "Goods purchase", sup.name)))
    freight_vendor = vendor("V021")
    freight = int(round(product_net * FREIGHT_RATIO, -1))
    entries.extend(bill(ctx, freight_vendor, month_end(y, m), freight,
                        ctx.narr(f"Outbound freight for {label} dispatches", f"Freight {label}", "Raj Logistics")))
    return entries
