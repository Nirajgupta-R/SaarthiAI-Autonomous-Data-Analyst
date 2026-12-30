"""Deterministic financial analytics over the canonical frame. Every number shown in the app comes from here."""
import numpy as np
import pandas as pd

from services.profiling import REFUND_WORDS, to_datetime, to_numeric

DIMENSIONS = ["product", "category", "region", "channel", "payment_method", "customer_id"]
FREQS = {"day": "D", "week": "W-MON", "month": "MS", "quarter": "QS", "year": "YS"}


def build_frame(df: pd.DataFrame, mapping: dict[str, str]) -> tuple[pd.DataFrame, dict]:
    """Canonical frame (role-named columns) + availability notes. `mapping` is role -> source column."""
    f = pd.DataFrame(index=df.index)
    f["_row"] = df.index
    notes = []
    for role, col in mapping.items():
        if col and col in df.columns:
            f[role] = df[col]
    if "date" in f:
        f["date"] = to_datetime(f["date"])
    for c in ("quantity", "unit_price", "revenue", "cost", "expense", "profit", "discount"):
        if c in f:
            f[c] = to_numeric(f[c])
    if "revenue" not in f and {"quantity", "unit_price"} <= set(f.columns):
        f["revenue"] = f["quantity"] * f["unit_price"]
        notes.append("Revenue derived as quantity × unit price (no revenue column mapped).")
    cost_col = (mapping.get("cost") or "").lower()
    if "cost" in f and "quantity" in f and "unit" in cost_col:
        f["cost"] = f["cost"] * f["quantity"]
        notes.append(f"'{mapping['cost']}' treated as per-unit cost and multiplied by quantity.")
    if "discount" in f and f["discount"].dropna().between(0, 1).all() and "revenue" in f:
        f["discount"] = f["discount"] * f["revenue"]
        notes.append("Discount values are rates (0–1); converted to amounts using line revenue.")
    if "refund" in f:
        f["refunded"] = f["refund"].astype("string").str.strip().str.lower().isin(REFUND_WORDS).fillna(False).astype(bool)
        notes.append("Rows flagged as returned/refunded are excluded from valid revenue, cost and profit.")
    else:
        f["refunded"] = False
    for d in DIMENSIONS:
        if d in f:
            f[d] = f[d].astype("string").fillna("(missing)")
    if "date" in f:
        f = f[f["date"].notna()] if f["date"].notna().any() else f
    avail = {
        "date": "date" in f, "revenue": "revenue" in f, "cost": "cost" in f, "expense": "expense" in f,
        "profit_col": "profit" in f, "orders": True, "customers": "customer_id" in f, "quantity": "quantity" in f,
        "refund": "refund" in f, "discount": "discount" in f, "dimensions": [d for d in DIMENSIONS if d in f],
    }
    avail["gross_profit"] = avail["revenue"] and (avail["cost"] or avail["profit_col"])
    avail["net_profit"] = avail["gross_profit"] and avail["expense"]
    return f, {"available": avail, "notes": notes}


def apply_filters(f: pd.DataFrame, start: str | None = None, end: str | None = None, filters: dict | None = None) -> pd.DataFrame:
    if "date" in f:
        if start:
            f = f[f["date"] >= pd.Timestamp(start)]
        if end:
            f = f[f["date"] < pd.Timestamp(end) + pd.Timedelta(days=1)]
    for k, v in (filters or {}).items():
        if v and k in f:
            f = f[f[k] == v]
    return f


def _valid(f):
    return f[~f["refunded"]]


def totals(f: pd.DataFrame, avail: dict) -> dict:
    v = _valid(f)
    t = {"rows": int(len(f))}
    t["revenue"] = float(v["revenue"].sum()) if avail["revenue"] else None
    t["cost"] = float(v["cost"].sum()) if avail["cost"] else None
    t["expense"] = float(f["expense"].sum()) if avail["expense"] else None  # operating expenses are incurred even on returns
    if avail["revenue"] and avail["cost"]:
        t["gross_profit"] = t["revenue"] - t["cost"]
    elif avail["profit_col"]:
        t["gross_profit"] = float(v["profit"].sum())
    else:
        t["gross_profit"] = None
    t["net_profit"] = (t["gross_profit"] - t["expense"]) if (t["gross_profit"] is not None and t["expense"] is not None) else None
    t["net_margin"] = (t["net_profit"] / t["revenue"] * 100) if (t["net_profit"] is not None and t["revenue"]) else None
    t["gross_margin"] = (t["gross_profit"] / t["revenue"] * 100) if (t["gross_profit"] is not None and t["revenue"]) else None
    t["orders"] = int(v["order_id"].nunique()) if "order_id" in v else int(len(v))
    t["aov"] = (t["revenue"] / t["orders"]) if (t["revenue"] is not None and t["orders"]) else None
    t["customers"] = int(v["customer_id"].nunique()) if avail["customers"] else None
    t["refunded_rows"] = int(f["refunded"].sum())
    t["refund_value"] = float(f.loc[f["refunded"], "revenue"].sum()) if avail["revenue"] else None
    t["discount"] = float(v["discount"].sum()) if avail["discount"] else None
    t["quantity"] = float(v["quantity"].sum()) if avail["quantity"] else None
    return t


def comparison_windows(f: pd.DataFrame, start: str | None, end: str | None):
    """Previous equivalent period. With an explicit range: same-length window before it.
    Without: latest calendar month in the data vs the month before."""
    if "date" not in f or f["date"].isna().all():
        return None
    if start and end:
        s, e = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
        return (s, e), (s - (e - s), s), "vs previous equivalent period"
    last = f["date"].max()
    cur_s = pd.Timestamp(last.year, last.month, 1)
    prev_s = cur_s - pd.offsets.MonthBegin(1)
    return (cur_s, last + pd.Timedelta(days=1)), (prev_s, cur_s), f"{cur_s:%b %Y} vs {prev_s:%b %Y}"


KPI_DEFS = [
    ("revenue", "Total Revenue", "money", "Sum of revenue on valid (non-refunded) rows", True),
    ("cost", "Total Cost (COGS)", "money", "Sum of cost of goods sold on valid rows", False),
    ("gross_profit", "Gross Profit", "money", "Revenue − Cost of Goods Sold", True),
    ("net_profit", "Net Profit", "money", "Gross Profit − Operating Expenses", True),
    ("net_margin", "Profit Margin", "pct", "(Net Profit ÷ Revenue) × 100", True),
    ("orders", "Total Orders", "count", "Distinct order IDs (or valid rows if no order ID)", True),
    ("aov", "Average Order Value", "money", "Total Revenue ÷ Valid Order Count", True),
    ("customers", "Total Customers", "count", "Distinct customer IDs on valid rows", True),
]
MISSING_REASON = {
    "revenue": "Revenue unavailable: no revenue/sales column (or quantity × price) mapped.",
    "cost": "Cost unavailable: cost or COGS data is missing.",
    "gross_profit": "Profit calculation unavailable: cost or expense data is missing.",
    "net_profit": "Net profit unavailable: operating expense data is missing.",
    "net_margin": "Profit margin unavailable: net profit cannot be calculated.",
    "aov": "AOV unavailable: revenue is missing.",
    "customers": "Customer count unavailable: no customer ID column mapped.",
}


def kpis(f: pd.DataFrame, avail: dict, start=None, end=None) -> dict:
    cur = totals(f, avail)
    win = comparison_windows(f, start, end)
    cmp_cur = cmp_prev = None
    label = None
    if win:
        (cs, ce), (ps, pe), label = win
        cmp_cur = totals(f[(f["date"] >= cs) & (f["date"] < ce)], avail)
        cmp_prev = totals(f[(f["date"] >= ps) & (f["date"] < pe)], avail)
        if not cmp_prev["rows"]:
            cmp_cur = cmp_prev = None
    cards = []
    for key, lbl, unit, formula, up_good in KPI_DEFS:
        if key == "cost" and not avail["cost"] and avail["expense"]:
            key, lbl, formula = "expense", "Total Expenses", "Sum of operating expenses"
        val = cur.get(key)
        card = {"key": key, "label": lbl, "unit": unit, "formula": formula, "value": val, "available": val is not None,
                "reason": None if val is not None else MISSING_REASON.get(key, "Unavailable for this dataset."),
                "change_pct": None, "prev": None, "current_window": None, "status": "neutral", "explanation": "", "comparison_label": label}
        if val is not None and cmp_cur and cmp_prev:
            c, p = cmp_cur.get(key), cmp_prev.get(key)
            if c is not None and p not in (None, 0):
                ch = ((c - p) / abs(p) * 100) if unit != "pct" else (c - p)
                card.update(prev=p, current_window=c, change_pct=round(ch, 2))
                good = (ch >= 0) == up_good
                card["status"] = "positive" if good and abs(ch) >= 0.5 else ("negative" if not good and abs(ch) >= 0.5 else "neutral")
                word = "up" if ch >= 0 else "down"
                suffix = " pts" if unit == "pct" else "%"
                card["explanation"] = f"{lbl} is {word} {abs(ch):.1f}{suffix} ({label})."
        if val is not None and not card["explanation"]:
            card["explanation"] = "No earlier equivalent period available for comparison."
        if key == "net_margin" and val is not None:
            card["explanation"] += " Business is " + ("profitable" if val > 0 else "loss-making") + " overall."
        cards.append(card)
    return {"cards": cards, "totals": cur, "comparison_label": label}


def timeseries(f: pd.DataFrame, avail: dict, freq: str = "month") -> list[dict]:
    if "date" not in f or not len(f):
        return []
    rule = FREQS.get(freq, "MS")
    v = _valid(f).set_index("date")
    agg = {}
    for c in ("revenue", "cost", "quantity", "discount", "profit"):
        if c in v:
            agg[c] = v[c].resample(rule).sum()
    if "expense" in f:
        agg["expense"] = f.set_index("date")["expense"].resample(rule).sum()
    agg["orders"] = (v["order_id"].resample(rule).nunique() if "order_id" in v else v["_row"].resample(rule).count())
    out = pd.DataFrame(agg).fillna(0)
    if avail["gross_profit"]:
        out["gross_profit"] = (out["revenue"] - out["cost"]) if "cost" in out else out["profit"]
    if avail["net_profit"]:
        out["net_profit"] = out["gross_profit"] - out["expense"]
    if "revenue" in out:
        out["growth_pct"] = out["revenue"].pct_change().replace([np.inf, -np.inf], np.nan) * 100
    out = out.round(2).replace({np.nan: None})
    return [{"period": i.strftime("%Y-%m-%d"), **r} for i, r in zip(out.index, out.to_dict("records"))]


def breakdown(f: pd.DataFrame, avail: dict, dim: str, top: int = 15, sort: str = "revenue") -> list[dict]:
    if dim not in f or not avail["revenue"]:
        return []
    v = _valid(f)
    g = v.groupby(dim)
    out = pd.DataFrame({"revenue": g["revenue"].sum()})
    if "cost" in v:
        out["cost"] = g["cost"].sum()
        out["gross_profit"] = out["revenue"] - out["cost"]
    elif "profit" in v:
        out["gross_profit"] = g["profit"].sum()
    if "expense" in f:
        out["expense"] = f.groupby(dim)["expense"].sum()
        if "gross_profit" in out:
            out["net_profit"] = out["gross_profit"] - out["expense"].fillna(0)
    if "quantity" in v:
        out["quantity"] = g["quantity"].sum()
    if "discount" in v:
        out["discount"] = g["discount"].sum()
        out["discount_rate"] = out["discount"] / (out["revenue"] + out["discount"]).replace(0, np.nan) * 100
    out["orders"] = g["order_id"].nunique() if "order_id" in v else g.size()
    if "profit_basis" not in out:
        pcol = "net_profit" if "net_profit" in out else ("gross_profit" if "gross_profit" in out else None)
        if pcol:
            out["margin_pct"] = out[pcol] / out["revenue"].replace(0, np.nan) * 100
    tot_rows = f.groupby(dim).size()
    out["refund_rate"] = (f[f["refunded"]].groupby(dim).size().reindex(out.index).fillna(0) / tot_rows.reindex(out.index)) * 100
    out["share_pct"] = out["revenue"] / out["revenue"].sum() * 100 if out["revenue"].sum() else 0
    key = sort if sort in out else "revenue"
    out = out.sort_values(key, ascending=False)
    if top:
        out = out.head(top) if sort != "worst" else out.tail(top)
    out = out.round(2).replace({np.nan: None})
    return [{"segment": str(i), **r} for i, r in zip(out.index, out.to_dict("records"))]


def waterfall(t: dict) -> list[dict]:
    if t["revenue"] is None:
        return []
    steps = [{"name": "Revenue", "value": t["revenue"], "type": "total"}]
    if t["cost"] is not None:
        steps.append({"name": "COGS", "value": -t["cost"], "type": "delta"})
    if t["gross_profit"] is not None:
        steps.append({"name": "Gross Profit", "value": t["gross_profit"], "type": "total"})
    if t["expense"] is not None:
        steps.append({"name": "Operating Expenses", "value": -t["expense"], "type": "delta"})
    if t["net_profit"] is not None:
        steps.append({"name": "Net Profit", "value": t["net_profit"], "type": "total"})
    return [{**s, "value": round(s["value"], 2)} for s in steps]


def correlations(f: pd.DataFrame) -> list[dict]:
    num = [c for c in ("revenue", "cost", "expense", "quantity", "discount", "unit_price") if c in f]
    if len(num) < 2:
        return []
    m = f[num].corr().round(3)
    out = []
    for i, a in enumerate(num):
        for b in num[i + 1:]:
            if pd.notna(m.loc[a, b]):
                out.append({"a": a, "b": b, "r": float(m.loc[a, b])})
    return sorted(out, key=lambda x: -abs(x["r"]))


def describe(f: pd.DataFrame) -> list[dict]:
    num = [c for c in ("revenue", "cost", "expense", "quantity", "discount", "unit_price", "profit") if c in f]
    if not num:
        return []
    d = f[num].describe().T.round(2).replace({np.nan: None})
    return [{"metric": i, **r} for i, r in zip(d.index, d.to_dict("records"))]


def period_drivers(f: pd.DataFrame, avail: dict, dim: str) -> dict:
    """Latest month vs previous month: change by segment (used for 'why did revenue drop')."""
    win = comparison_windows(f, None, None)
    if not win or dim not in f or not avail["revenue"]:
        return {}
    (cs, ce), (ps, pe), label = win
    cur = _valid(f[(f["date"] >= cs) & (f["date"] < ce)]).groupby(dim)["revenue"].sum()
    prev = _valid(f[(f["date"] >= ps) & (f["date"] < pe)]).groupby(dim)["revenue"].sum()
    d = pd.DataFrame({"current": cur, "previous": prev}).fillna(0)
    d["change"] = d["current"] - d["previous"]
    d = d.sort_values("change")
    return {"label": label, "total_current": float(cur.sum()), "total_previous": float(prev.sum()),
            "segments": [{"segment": str(i), **{k: round(float(x), 2) for k, x in r.items()}} for i, r in zip(d.index, d.to_dict("records"))][:12],
            "note": "Current month may be partial if the data ends mid-month." if (ce - cs).days < 28 else None}
