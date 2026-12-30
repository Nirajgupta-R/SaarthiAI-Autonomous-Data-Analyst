"""Data profiling: type detection, semantic column-role mapping with confidence, cleaning, transparent quality score."""
import re

import numpy as np
import pandas as pd

ROLES: dict[str, dict] = {
    "date": {"kind": "date", "names": ["order_date", "transaction_date", "invoice_date", "date", "order date", "txn_date", "created_at", "timestamp", "day", "month", "period"]},
    "order_id": {"kind": "id", "names": ["order_id", "order id", "orderid", "invoice_id", "invoice", "transaction_id", "txn_id", "order_no", "order number"]},
    "customer_id": {"kind": "id", "names": ["customer_id", "customer id", "customerid", "customer", "client_id", "client", "customer_name", "buyer"]},
    "product": {"kind": "text", "names": ["product", "product_name", "item", "item_name", "sku", "product_id", "product name", "sub_category", "subcategory"]},
    "category": {"kind": "text", "names": ["category", "product_category", "segment", "department", "sub_category", "category_name"]},
    "region": {"kind": "text", "names": ["region", "state", "city", "country", "location", "zone", "territory", "market"]},
    "channel": {"kind": "text", "names": ["channel", "sales_channel", "source", "platform", "store"]},
    "payment_method": {"kind": "text", "names": ["payment_method", "payment", "payment_mode", "payment_type", "pay_method"]},
    "quantity": {"kind": "num", "names": ["quantity", "qty", "units", "units_sold", "quantity_sold", "volume"]},
    "unit_price": {"kind": "num", "names": ["unit_price", "price", "selling_price", "mrp", "rate", "unit price"]},
    "revenue": {"kind": "num", "names": ["revenue", "sales", "total_sales", "amount", "sales_amount", "net_sales", "total", "total_amount", "gross_sales", "turnover", "order_value"]},
    "cost": {"kind": "num", "names": ["cost", "cogs", "purchase_cost", "cost_of_goods", "cost_of_goods_sold", "product_cost", "total_cost", "unit_cost"]},
    "expense": {"kind": "num", "names": ["expense", "expenses", "operating_cost", "operating_expense", "opex", "overhead", "marketing_cost", "marketing_expense", "shipping_cost", "delivery_cost"]},
    "profit": {"kind": "num", "names": ["profit", "net_profit", "gross_profit", "margin_amount", "earnings"]},
    "discount": {"kind": "num", "names": ["discount", "discount_amount", "discount_pct", "discount_percent", "markdown"]},
    "refund": {"kind": "flag", "names": ["refund", "returned", "return", "is_returned", "refund_status", "return_status", "status", "order_status"]},
}
REFUND_WORDS = {"yes", "y", "true", "1", "returned", "refunded", "return", "refund", "cancelled", "canceled"}
CURRENCY_RE = re.compile(r"[₹$€£¥,\s]|INR|USD|EUR|GBP|Rs\.?", re.I)


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


def to_numeric(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce")
    t = s.astype("string").str.replace(CURRENCY_RE, "", regex=True).str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    t = t.str.rstrip("%")
    return pd.to_numeric(t, errors="coerce")


def to_datetime(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    sample = s.dropna().astype(str).head(200)
    dayfirst = bool(sample.str.match(r"^(1[3-9]|2\d|3[01])[/-]").any())
    return pd.to_datetime(s, errors="coerce", dayfirst=dayfirst, format="mixed")


def detect_type(s: pd.Series) -> tuple[str, float]:
    """Returns (dtype, validity) where validity = share of non-null values that parse as that type."""
    nn = s.dropna()
    nn = nn[nn.astype(str).str.strip() != ""]
    if len(nn) == 0:
        return "empty", 1.0
    num = to_numeric(nn).notna().mean()
    if num >= 0.9:
        return "number", float(num)
    looks_date = nn.astype(str).head(200).str.contains(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{2,4}", regex=True).mean()
    if looks_date >= 0.6:
        dt = to_datetime(nn).notna().mean()
        if dt >= 0.8:
            return "date", float(dt)
    uniq = nn.nunique()
    low = {str(v).strip().lower() for v in nn.unique()[:20]}
    if uniq <= 2 and low <= REFUND_WORDS | {"no", "n", "false", "0", "completed", "delivered"}:
        return "boolean", 1.0
    return ("category" if uniq <= max(50, len(nn) * 0.05) else "text"), 1.0


def suggest_mapping(df: pd.DataFrame, types: dict[str, str], saved: dict | None = None) -> dict[str, dict]:
    """role -> {column, confidence, reason, alternatives}. Name match + type compatibility; ambiguity lowers confidence."""
    result: dict[str, dict] = {}
    used: set[str] = set()
    ncols = {c: norm(c) for c in df.columns}
    for role, spec in ROLES.items():
        cands = []
        for col, n in ncols.items():
            score = 0.0
            for i, name in enumerate(spec["names"]):
                nn = norm(name)
                if n == nn:
                    score = max(score, 0.95 - i * 0.01)
                elif nn in n.split("_") or (len(nn) > 3 and nn in n):
                    score = max(score, 0.7 - i * 0.01)
            t = types.get(col)
            kind = spec["kind"]
            if score and kind == "num" and t != "number":
                score *= 0.3
            if score and kind == "date" and t != "date":
                score *= 0.3
            if score and kind == "flag" and t not in ("boolean", "category"):
                score *= 0.4
            if score > 0.25:
                cands.append((score, col))
        if kind_fallback := (spec["kind"] == "date" and not cands):
            cands = [(0.55, c) for c, t in types.items() if t == "date"][:1]
        cands.sort(reverse=True)
        cands = [c for c in cands if c[1] not in used]
        if cands:
            conf = cands[0][0]
            if len(cands) > 1 and cands[1][0] > conf - 0.1:
                conf -= 0.2  # ambiguous: ask user to confirm
            result[role] = {"column": cands[0][1], "confidence": round(max(conf, 0.05), 2),
                            "reason": "type-inferred" if kind_fallback else "name + type match",
                            "alternatives": [c[1] for c in cands[1:4]]}
            used.add(cands[0][1])
    if saved:  # previously confirmed mapping for the same column signature wins
        for role, col in saved.items():
            if col in df.columns:
                result[role] = {"column": col, "confidence": 1.0, "reason": "saved mapping", "alternatives": []}
    return result


def clean(df: pd.DataFrame, types: dict[str, str]) -> tuple[pd.DataFrame, list[str]]:
    """Returns the cleaned analytical copy + a log of operations. The original is stored separately, untouched."""
    ops = []
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object or str(out[c].dtype) == "string":
            out[c] = out[c].astype("string").str.strip().replace("", pd.NA)
    before = len(out)
    out = out.drop_duplicates().reset_index(drop=True)
    if before - len(out):
        ops.append(f"Removed {before - len(out)} exact duplicate rows")
    for c, t in types.items():
        if t == "number":
            bad = int(out[c].notna().sum() - to_numeric(out[c]).notna().sum())
            out[c] = to_numeric(out[c])
            ops.append(f"Converted '{c}' to numeric" + (f" ({bad} invalid values set to missing)" if bad else ""))
        elif t == "date":
            out[c] = to_datetime(out[c])
            ops.append(f"Parsed '{c}' as dates")
    ops.append("Trimmed whitespace in text columns")
    return out, ops


def profile(df: pd.DataFrame) -> dict:
    rows, ncols = len(df), df.shape[1]
    cols, types = [], {}
    total_cells = rows * ncols or 1
    missing_cells, valid_num, valid_den, incons, text_cells = 0, 0.0, 0, 0, 0
    for c in df.columns:
        s = df[c]
        blank = s.isna() | (s.astype(str).str.strip() == "")
        miss = int(blank.sum())
        missing_cells += miss
        t, validity = detect_type(s)
        types[c] = t
        nonnull = rows - miss
        if t in ("number", "date"):
            valid_num += validity * nonnull
            valid_den += nonnull
        if t in ("category", "text", "boolean"):
            v = s[~blank].astype(str)
            text_cells += len(v)
            ws = (v != v.str.strip()).sum()
            canon = v.str.strip().str.lower()
            case_variants = canon.map(v.groupby(canon).nunique()).gt(1).sum() if len(v) else 0
            incons += int(ws + case_variants)
        stats = {}
        if t == "number":
            n = to_numeric(s)
            stats = {"min": float(n.min()), "max": float(n.max()), "mean": float(n.mean()),
                     "negatives": int((n < 0).sum())} if n.notna().any() else {}
        elif t == "date":
            d = to_datetime(s)
            stats = {"min": str(d.min().date()) if d.notna().any() else None, "max": str(d.max().date()) if d.notna().any() else None}
        cols.append({"name": c, "dtype": t, "missing": miss, "missing_pct": round(miss / rows * 100, 2) if rows else 0,
                     "unique": int(s.nunique()), "validity": round(validity * 100, 1),
                     "sample": [str(x) for x in s.dropna().astype(str).unique()[:3]], "stats": stats})
    dups = int(df.duplicated().sum())
    completeness = 1 - missing_cells / total_cells
    validity = (valid_num / valid_den) if valid_den else 1.0
    uniqueness = 1 - dups / rows if rows else 1.0
    consistency = 1 - incons / text_cells if text_cells else 1.0
    weights = {"completeness": 0.35, "validity": 0.30, "uniqueness": 0.20, "consistency": 0.15}
    comps = {"completeness": completeness, "validity": validity, "uniqueness": uniqueness, "consistency": consistency}
    score = sum(comps[k] * w for k, w in weights.items()) * 100
    issues = []
    for col in cols:
        if col["missing_pct"] > 5:
            issues.append({"severity": "warning" if col["missing_pct"] < 30 else "critical", "column": col["name"],
                           "message": f"{col['missing_pct']}% missing values", "suggestion": "Review source export or exclude column from analysis"})
        if col["dtype"] in ("number", "date") and col["validity"] < 100:
            issues.append({"severity": "warning", "column": col["name"], "message": f"{round(100 - col['validity'], 1)}% values not parseable as {col['dtype']}",
                           "suggestion": "Invalid values are set to missing in the cleaned copy"})
        if col["dtype"] == "number" and col["stats"].get("negatives") and norm(col["name"]) in ("quantity", "qty", "price", "unit_price"):
            issues.append({"severity": "warning", "column": col["name"], "message": f"{col['stats']['negatives']} negative values", "suggestion": "Check for returns encoded as negative rows"})
    if dups:
        issues.append({"severity": "warning", "column": None, "message": f"{dups} exact duplicate rows", "suggestion": "Duplicates are removed in the cleaned copy"})
    if incons:
        issues.append({"severity": "info", "column": None, "message": f"{incons} text values with stray whitespace or inconsistent casing", "suggestion": "Whitespace is trimmed in the cleaned copy"})
    return {
        "rows": rows, "columns": ncols, "types": types, "column_profiles": cols, "duplicates": dups,
        "missing_cells": missing_cells, "missing_pct": round(missing_cells / total_cells * 100, 2),
        "quality": {"score": round(score, 1), "components": {k: round(v * 100, 1) for k, v in comps.items()}, "weights": weights,
                    "formula": "score = 35% completeness + 30% validity + 20% uniqueness + 15% consistency",
                    "definitions": {"completeness": "share of non-empty cells", "validity": "share of numeric/date values that parse correctly",
                                    "uniqueness": "share of rows that are not exact duplicates", "consistency": "share of text values without stray whitespace or case variants"}},
        "issues": issues,
    }


def signature(columns: list[str]) -> str:
    return "|".join(sorted(norm(c) for c in columns))


def jsonable(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, pd.Timestamp):
        return v.isoformat() if not pd.isna(v) else None
    if v is pd.NA or v is pd.NaT or (isinstance(v, float) and np.isnan(v)):
        return None
    return v
