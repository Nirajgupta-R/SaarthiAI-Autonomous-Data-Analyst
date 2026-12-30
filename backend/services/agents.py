"""Multi-agent layer. Each agent is an independent unit wrapping allowlisted analytical tools; the orchestrator
runs them, records real execution status/timing/errors, and never reports success for a failed task."""
import time
import traceback
import uuid
from datetime import datetime, timezone

import pandas as pd

from lib.db import db
from services import analytics as A
from services import insights as I
from services import ml

# ---------- allowlisted tools (the only operations the AI can trigger) ----------

def t_kpis(f, avail, ctx, **_):
    k = A.kpis(f, avail, ctx.get("start"), ctx.get("end"))
    return {"cards": [{x: c[x] for x in ("label", "value", "unit", "change_pct", "comparison_label", "available", "reason")} for c in k["cards"]], "totals": k["totals"]}


def t_breakdown(f, avail, ctx, dimension="product", sort="revenue", top=10, order="desc", **_):
    if dimension not in avail["dimensions"]:
        return {"error": f"No '{dimension}' column is mapped in this dataset. Available: {', '.join(avail['dimensions']) or 'none'}"}
    rows = A.breakdown(f, avail, dimension, top=0, sort=sort)
    if not rows:
        return {"error": "Revenue is not available for a breakdown."}
    if sort not in rows[0]:
        return {"error": f"Metric '{sort}' is not available (missing source data). Available: {', '.join(k for k in rows[0] if k != 'segment')}"}
    rows = rows[::-1] if order == "asc" else rows
    return {"dimension": dimension, "sorted_by": sort, "order": order, "total_segments": len(rows), "rows": rows[: int(top or 10)]}


def t_trend(f, avail, ctx, freq="month", **_):
    ts = A.timeseries(f, avail, freq)
    return {"freq": freq, "rows": ts[-24:]} if ts else {"error": "No date column mapped — trends unavailable."}


def t_period_drivers(f, avail, ctx, dimension="category", **_):
    d = A.period_drivers(f, avail, dimension)
    return d or {"error": f"Cannot compare periods (needs date, revenue and '{dimension}')."}


def t_losses(f, avail, ctx, **_):
    if not avail["gross_profit"]:
        return {"error": "Profit calculation unavailable: cost or expense data is missing."}
    return {"issues": I.loss_investigation(f, avail, ctx["currency"])}


def t_forecast(f, avail, ctx, metric="revenue", horizon=3, **_):
    r = ml.forecast(f, metric, int(horizon or 3), "month")
    if r.get("ok"):
        r = {k: r[k] for k in ("metric", "frequency", "model", "metrics", "validation", "forecast", "confidence", "limitations")}
    return r


def t_anomalies(f, avail, ctx, **_):
    r = ml.anomalies(f, avail)
    return {"count": len(r["anomalies"]), "top": r["anomalies"][:8], "disclaimer": r["disclaimer"]}


def t_recommendations(f, avail, ctx, **_):
    an = ml.anomalies(f, avail)["anomalies"]
    return {"recommendations": I.recommendations(f, avail, ctx["currency"], an)[:6]}


def t_quality(f, avail, ctx, **_):
    ds = ctx["dataset"]
    return {"quality": ds["profile"]["quality"], "issues": ds["profile"]["issues"][:8], "rows": ds["profile"]["rows"], "duplicates": ds["profile"]["duplicates"]}


def t_stats(f, avail, ctx, **_):
    return {"describe": A.describe(f), "correlations": A.correlations(f)[:6]}


TOOLS = {
    "get_kpis": (t_kpis, "Headline KPIs (revenue, cost, gross/net profit, margin, orders, AOV, customers) with period comparison"),
    "segment_breakdown": (t_breakdown, "Rank segments. args: dimension in [product,category,region,channel,payment_method,customer_id]; sort in [revenue,gross_profit,net_profit,margin_pct,cost,expense,quantity,orders,refund_rate,discount_rate]; order asc|desc; top int"),
    "revenue_trend": (t_trend, "Time series of revenue/cost/profit/orders. args: freq in [day,week,month,quarter,year]"),
    "period_drivers": (t_period_drivers, "Latest month vs previous month revenue change by segment (explains increases/decreases). args: dimension"),
    "loss_investigation": (t_losses, "Loss-making segments, declining margins, high expense ratios, revenue declines"),
    "forecast": (t_forecast, "Forecast a metric with chronological validation. args: metric in [revenue,quantity,orders,expense]; horizon int months"),
    "detect_anomalies": (t_anomalies, "Statistical anomalies in revenue, expenses, transactions, refund rates"),
    "recommendations": (t_recommendations, "Evidence-backed prioritized business recommendations"),
    "data_quality": (t_quality, "Data quality score, components and issues"),
    "descriptive_stats": (t_stats, "Descriptive statistics and correlations of numeric fields"),
}


def run_tool(name: str, args: dict, f, avail, ctx) -> dict:
    if name not in TOOLS:
        return {"error": f"Tool '{name}' is not allowlisted."}
    fn = TOOLS[name][0]
    clean = {k: v for k, v in (args or {}).items() if isinstance(v, (str, int, float))}
    return fn(f, avail, ctx, **clean)


# ---------- agents ----------

TOOL_TO_AGENT = {
    "get_kpis": "data_analyst",
    "segment_breakdown": "data_analyst",
    "revenue_trend": "data_analyst",
    "period_drivers": "data_analyst",
    "descriptive_stats": "data_analyst",
    "loss_investigation": "financial",
    "forecast": "forecasting",
    "detect_anomalies": "anomaly",
    "recommendations": "insight",
    "data_quality": "data_quality",
}


def get_agent_for_tool(tool_name: str) -> str:
    agent_key = TOOL_TO_AGENT.get(tool_name, "data_analyst")
    return AGENTS[agent_key][0]


AGENTS = {
    "data_quality": ("Data Quality Agent", ["data_quality"]),
    "data_analyst": ("Data Analyst Agent", ["get_kpis", "descriptive_stats", "revenue_trend"]),
    "financial": ("Financial Intelligence Agent", ["loss_investigation"]),
    "forecasting": ("Forecasting Agent", ["forecast"]),
    "anomaly": ("Anomaly Detection Agent", ["detect_anomalies"]),
    "insight": ("Business Insight Agent", ["recommendations"]),
}


def _summarize(agent: str, out: dict) -> str:
    try:
        if agent == "data_quality":
            q = out["data_quality"]["quality"]
            return f"Quality score {q['score']}/100; {len(out['data_quality']['issues'])} issues flagged."
        if agent == "data_analyst":
            t = out["get_kpis"]["totals"]
            return f"Computed KPIs over {t['rows']:,} rows; {len(out['descriptive_stats']['correlations'])} correlations analysed."
        if agent == "financial":
            r = out["loss_investigation"]
            return r.get("error") or f"{len(r['issues'])} profitability issues identified."
        if agent == "forecasting":
            r = out["forecast"]
            return f"{r['model']} selected (MAE {r['metrics']['mae']:,.0f})." if r.get("model") else f"Skipped: {r.get('reason')}"
        if agent == "anomaly":
            return f"{out['detect_anomalies']['count']} anomalies flagged."
        if agent == "insight":
            return f"{len(out['recommendations']['recommendations'])} recommendations generated."
    except Exception:  # noqa: BLE001
        pass
    return "Completed."


async def run_pipeline(user_id: str, ds: dict, f: pd.DataFrame, avail: dict, ctx: dict, agents: list[str] | None = None) -> dict:
    run_id = str(uuid.uuid4())
    started = datetime.now(timezone.utc)
    steps, results = [], {}
    for key in agents or list(AGENTS):
        name, tools = AGENTS[key]
        t0 = time.perf_counter()
        step = {"agent": key, "name": name, "tools": tools, "status": "running", "started_at": datetime.now(timezone.utc).isoformat()}
        try:
            out = {t: run_tool(t, {}, f, avail, ctx) for t in tools}
            errs = [v["error"] for v in out.values() if isinstance(v, dict) and v.get("error")]
            step.update(status="skipped" if errs and len(errs) == len(tools) else "completed", summary=errs[0] if errs and len(errs) == len(tools) else _summarize(key, out))
            if key == "forecasting" and out["forecast"].get("ok") is False:
                step.update(status="skipped", summary=out["forecast"]["reason"])
            results[key] = out
        except Exception as e:  # noqa: BLE001
            step.update(status="failed", summary=f"{type(e).__name__}: {str(e)[:200]}", trace=traceback.format_exc()[-600:])
        step["duration_ms"] = round((time.perf_counter() - t0) * 1000)
        steps.append(step)
    status = "failed" if all(s["status"] == "failed" for s in steps) else ("partial" if any(s["status"] == "failed" for s in steps) else "completed")
    doc = {"id": run_id, "user_id": user_id, "dataset_id": ds["id"], "workspace_id": ds["workspace_id"], "dataset_name": ds["name"],
           "filters": {k: ctx.get(k) for k in ("start", "end")}, "status": status, "steps": steps,
           "started_at": started.isoformat(), "finished_at": datetime.now(timezone.utc).isoformat()}
    await db.agent_runs.insert_one(dict(doc))
    doc["results"] = results
    return doc
