"""Loss investigation, evidence-backed recommendations and the executive summary — rule-based over computed analytics."""
import pandas as pd

from services import analytics as A


def _money(x, cur):
    return f"{cur} {x:,.0f}" if x is not None else "n/a"


def loss_investigation(f: pd.DataFrame, avail: dict, cur: str) -> list[dict]:
    issues = []
    tot = A.totals(f, avail)
    pkey = "net_profit" if avail["net_profit"] else "gross_profit"
    if avail["gross_profit"]:
        for dim in ("product", "category", "region", "channel"):
            if dim not in f:
                continue
            rows = A.breakdown(f, avail, dim, top=0)
            for r in rows:
                p = r.get(pkey)
                if p is not None and p < 0:
                    hi_rev = r["share_pct"] and r["share_pct"] >= 100 / max(len(rows), 1)
                    factors = []
                    if r.get("discount_rate") and r["discount_rate"] > 10:
                        factors.append(f"average discount rate of {r['discount_rate']:.1f}%")
                    if r.get("cost") and r["revenue"] and r["cost"] / r["revenue"] > 0.9:
                        factors.append(f"COGS at {r['cost'] / r['revenue'] * 100:.0f}% of revenue")
                    if r.get("expense") and r["revenue"] and r["expense"] / r["revenue"] > 0.25:
                        factors.append(f"operating expenses at {r['expense'] / r['revenue'] * 100:.0f}% of revenue")
                    if r.get("refund_rate") and r["refund_rate"] > 8:
                        factors.append(f"refund rate of {r['refund_rate']:.1f}%")
                    issues.append({
                        "id": f"loss-{dim}-{r['segment']}", "title": f"{dim.replace('_', ' ').title()} '{r['segment']}' is operating at a loss",
                        "dimension": dim, "segment": r["segment"], "impact": p, "impact_label": f"{pkey.replace('_', ' ')} of {_money(p, cur)}",
                        "evidence": {"revenue": r["revenue"], "cost": r.get("cost"), "expense": r.get("expense"), pkey: p, "margin_pct": r.get("margin_pct"),
                                     "orders": r["orders"], "discount_rate": r.get("discount_rate"), "refund_rate": r.get("refund_rate")},
                        "factors": factors or ["No single dominant factor in the available fields — requires investigation"],
                        "note": "High sales do not necessarily mean high profitability: this segment contributes meaningful revenue but loses money." if hi_rev else None,
                        "action": f"Review pricing, discounting and unit costs for {r['segment']}; compare its cost structure with profitable peers.",
                        "direction": "Reducing losses here would raise overall profit", "severity": "critical" if abs(p) > 0.02 * (tot["revenue"] or 1) else "high",
                        "confidence": "high" if r["orders"] >= 30 else "medium"})
    if avail["date"] and avail["revenue"] and avail["gross_profit"] and "category" in f:
        f2 = f.copy()
        f2["q"] = f2["date"].dt.to_period("Q")
        qs = sorted(f2["q"].unique())
        if len(qs) >= 3:
            last, prev = qs[-2], qs[-3]  # last complete vs prior
            for cat, g in f2[~f2["refunded"]].groupby("category"):
                def m(q):
                    x = g[g["q"] == q]
                    rev = x["revenue"].sum()
                    gp = (rev - x["cost"].sum()) if "cost" in x else x["profit"].sum()
                    return gp / rev * 100 if rev else None
                a, b = m(prev), m(last)
                if a is not None and b is not None and a - b > 5:
                    issues.append({"id": f"margin-{cat}", "title": f"Gross margin declining in category '{cat}'", "dimension": "category", "segment": str(cat),
                                   "impact": None, "impact_label": f"margin fell {a - b:.1f} pts ({prev} → {last})",
                                   "evidence": {f"margin_{prev}": round(a, 2), f"margin_{last}": round(b, 2)},
                                   "factors": ["Potential contributors: rising unit costs, deeper discounts or product mix shift — requires investigation"],
                                   "action": f"Investigate cost and discount changes in '{cat}' between {prev} and {last}.", "direction": "Restoring margin would increase gross profit",
                                   "severity": "high", "confidence": "medium", "note": None})
    if avail["expense"] and tot["revenue"]:
        ratio = tot["expense"] / tot["revenue"] * 100
        if ratio > 30:
            issues.append({"id": "opex-high", "title": "Operating expenses are high relative to revenue", "dimension": None, "segment": "overall",
                           "impact": tot["expense"], "impact_label": f"expenses = {ratio:.1f}% of revenue", "evidence": {"expense": tot["expense"], "revenue": tot["revenue"]},
                           "factors": ["Associated with overall thin net margin"], "action": "Break down operating expenses by type and review the largest lines.",
                           "direction": "Lower expense ratio improves net margin", "severity": "high", "confidence": "high", "note": None})
    if avail["date"] and avail["revenue"]:
        ts = A.timeseries(f, avail, "month")
        if len(ts) >= 4:
            last3 = [t["revenue"] for t in ts[-4:-1]]
            if last3[0] > last3[1] > last3[2]:
                drop = (last3[2] - last3[0]) / last3[0] * 100
                issues.append({"id": "rev-decline", "title": "Revenue declined for consecutive months", "dimension": None, "segment": "overall",
                               "impact": last3[2] - last3[0], "impact_label": f"{drop:.1f}% over the last 3 complete months", "evidence": {"months": [t["period"] for t in ts[-4:-1]], "revenue": last3},
                               "factors": ["Requires investigation: seasonality, demand or channel changes may contribute"], "action": "Use the AI Analyst to compare segment-level drivers month over month.",
                               "direction": "Reversing the trend protects revenue", "severity": "high", "confidence": "medium", "note": None})
    sev = {"critical": 0, "high": 1, "medium": 2}
    issues.sort(key=lambda i: (sev.get(i["severity"], 3), (i["impact"] or 0)))
    return issues[:20]


def recommendations(f: pd.DataFrame, avail: dict, cur: str, anomalies: list[dict] | None = None) -> list[dict]:
    recs = []
    for i in loss_investigation(f, avail, cur):
        recs.append({"id": f"rec-{i['id']}", "title": {"loss": "Review loss-making product", "margin": "Investigate declining margin", "opex": "Review operating expense structure", "rev": "Investigate revenue decline"}[i["id"].split("-")[0]] + (f": {i['segment']}" if i["segment"] != "overall" else ""),
                     "problem": i["title"], "evidence": i["impact_label"] + ("; " + "; ".join(i["factors"]) if i["factors"] else ""),
                     "impact": f"Up to {_money(abs(i['impact']), cur)} of losses addressable (not guaranteed)" if i["impact"] and i["impact"] < 0 and i["id"].startswith("loss") else "Qualitative opportunity",
                     "priority": "Critical" if i["severity"] == "critical" else "High", "action": i["action"], "confidence": i["confidence"],
                     "limitations": "Association, not proven causation. Based only on fields present in the dataset.", "source": "Financial Intelligence Agent"})
    if avail["gross_profit"] and "product" in f:
        rows = A.breakdown(f, avail, "product", top=0)
        if rows:
            margins = [r["margin_pct"] for r in rows if r.get("margin_pct") is not None]
            if margins:
                med = sorted(margins)[len(margins) // 2]
                for r in rows[:5]:
                    if r.get("margin_pct") is not None and 0 <= r["margin_pct"] < med * 0.5:
                        recs.append({"id": f"rec-lowmargin-{r['segment']}", "title": f"High-revenue, low-margin product: {r['segment']}", "problem": f"{r['segment']} is a top-5 revenue product with {r['margin_pct']:.1f}% margin vs median {med:.1f}%",
                                     "evidence": f"Revenue {_money(r['revenue'], cur)}, share {r['share_pct']:.1f}%", "impact": "Qualitative opportunity",
                                     "priority": "High", "action": "Review supplier cost and discount depth for this product before scaling promotions.", "confidence": "medium",
                                     "limitations": "Margin gap may reflect deliberate pricing strategy.", "source": "Financial Intelligence Agent"})
    if avail["discount"] and "category" in f:
        rows = A.breakdown(f, avail, "category", top=0)
        rates = [r["discount_rate"] for r in rows if r.get("discount_rate") is not None]
        if rates:
            avg = sum(rates) / len(rates)
            for r in rows:
                if r.get("discount_rate") and r["discount_rate"] > avg * 1.5 and r["discount_rate"] > 8:
                    recs.append({"id": f"rec-disc-{r['segment']}", "title": f"Evaluate discount levels in {r['segment']}", "problem": f"Discount rate {r['discount_rate']:.1f}% vs category average {avg:.1f}%",
                                 "evidence": f"Discounts {_money(r.get('discount'), cur)} on revenue {_money(r['revenue'], cur)}", "impact": "Qualitative opportunity", "priority": "Medium",
                                 "action": "Test reduced discount depth on a subset and measure conversion impact.", "confidence": "medium",
                                 "limitations": "Discounts may drive volume; elasticity is not observable in this data.", "source": "Data Analyst Agent"})
    for a in (anomalies or []):
        if a["kind"] == "Abnormal refund rate":
            recs.append({"id": f"rec-{a['id']}", "title": f"Review high return rate: {a.get('segment')}", "problem": a["explanation"], "evidence": f"Observed {a['observed']}% vs baseline {a['expected']}%",
                         "impact": "Qualitative opportunity", "priority": "High" if a["severity"] == "critical" else "Medium",
                         "action": "Investigate product quality, description accuracy and customer feedback for this product.", "confidence": "medium",
                         "limitations": "Refund reasons are not available in the data.", "source": "Anomaly Detection Agent"})
    if avail["revenue"] and "region" in f:
        rows = A.breakdown(f, avail, "region", top=0)
        if len(rows) >= 3:
            best = rows[0]
            recs.append({"id": "rec-region-best", "title": f"Double down on strongest region: {best['segment']}", "problem": f"{best['segment']} generates {best['share_pct']:.1f}% of revenue",
                         "evidence": f"Revenue {_money(best['revenue'], cur)} across {best['orders']} orders", "impact": "Qualitative opportunity", "priority": "Low",
                         "action": "Analyse what drives performance here (product mix, channel) and test replicating it in weaker regions.", "confidence": "medium",
                         "limitations": "Regional differences may reflect market size rather than execution.", "source": "Business Insight Agent"})
    order = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
    seen, out = set(), []
    for r in sorted(recs, key=lambda r: order[r["priority"]]):
        if r["id"] not in seen:
            seen.add(r["id"])
            out.append(r)
    return out[:15]


def executive_summary(f: pd.DataFrame, avail: dict, cur: str, k: dict) -> dict:
    t = k["totals"]
    s = {"revenue": t["revenue"], "net_profit": t["net_profit"], "gross_profit": t["gross_profit"], "margin": t["net_margin"] if t["net_margin"] is not None else t["gross_margin"]}
    s["profitability"] = ("Profitable" if (t["net_profit"] if t["net_profit"] is not None else t["gross_profit"]) > 0 else "Loss-making") if t["gross_profit"] is not None else "Unknown — cost data missing"
    for dim in ("category", "product"):
        if dim in f and avail["revenue"]:
            sort = "net_profit" if avail["net_profit"] else ("gross_profit" if avail["gross_profit"] else "revenue")
            rows = A.breakdown(f, avail, dim, top=0, sort=sort)
            if rows:
                s[f"best_{dim}"] = {"name": rows[0]["segment"], "value": rows[0].get(sort), "metric": sort}
                s[f"worst_{dim}"] = {"name": rows[-1]["segment"], "value": rows[-1].get(sort), "metric": sort}
    rc = next((c for c in k["cards"] if c["key"] == "revenue"), None)
    s["revenue_change_pct"] = rc["change_pct"] if rc else None
    s["comparison_label"] = k["comparison_label"]
    s["risks"] = [i["title"] for i in loss_investigation(f, avail, cur)[:4]]
    s["actions"] = [r["title"] for r in recommendations(f, avail, cur)[:4]]
    perf = []
    if t["revenue"] is not None:
        perf.append(f"Revenue of {_money(t['revenue'], cur)} from {t['orders']:,} orders")
    if s["revenue_change_pct"] is not None:
        perf.append(f"revenue {'grew' if s['revenue_change_pct'] >= 0 else 'declined'} {abs(s['revenue_change_pct']):.1f}% ({s['comparison_label']})")
    if s["margin"] is not None:
        perf.append(f"{'net' if t['net_margin'] is not None else 'gross'} margin {s['margin']:.1f}%")
    s["headline"] = "; ".join(perf) + "." if perf else "Not enough mapped financial fields to summarise performance."
    return s
