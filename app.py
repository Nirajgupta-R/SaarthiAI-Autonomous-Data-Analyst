import sys
import traceback
import os
import secrets
import uuid
import time
from dotenv import load_dotenv
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request, HTTPException, UploadFile, File, Form
from fastapi.responses import HTMLResponse, Response

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
BACKEND = ROOT / "backend"

if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from services import ml

from lib.db import db
from lib import store
from services import demo, profiling, analytics as A, insights as I, ingest
from services import ai as AI, agents, report as report_service

app = FastAPI(
    title="SaarthiAI",
    description="Autonomous AI Data Analyst and Business Intelligence Platform",
    version="1.0.0"
)



def make_json_safe(value):
    if isinstance(value, dict):
        return {str(k): make_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_json_safe(v) for v in value]
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value) if not isinstance(value, (dict, list, tuple)) else False:
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


@lru_cache(maxsize=1)
def get_demo_data():
    frame = demo.generate(seed=7)
    profile = profiling.profile(frame)
    mapping = profiling.suggest_mapping(
        frame,
        profile.get("types", {})
    )

    preview = frame.head(10).replace({np.nan: None}).to_dict(
        orient="records"
    )

    return {
        "dataset_name": "SaarthiAI Synthetic Business Dataset",
        "rows": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
        "column_names": list(frame.columns),
        "quality_score": profile.get("quality", {}).get("score"),
        "profile": make_json_safe(profile),
        "mapping": make_json_safe(mapping),
        "preview": make_json_safe(preview),
    }


@app.on_event("startup")
async def startup():
    await db.init()


@app.get("/", response_class=HTMLResponse)
async def dashboard():
    return HTMLResponse(DASHBOARD_HTML)


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "application": "SaarthiAI",
        "version": "1.0.0"
    }




@app.get("/api/report")
async def download_business_report(
    request: Request,
    dataset_id: str,
    report_type: str = "executive",
    start: str | None = None,
    end: str | None = None,
    region: str | None = None,
    category: str | None = None,
):
    if report_type not in report_service.TYPES:
        raise HTTPException(status_code=400, detail="Invalid report type.")

    user_id = request.cookies.get("saarthi_session")
    if not user_id:
        raise HTTPException(status_code=401, detail="Upload a dataset first.")

    ds, full_frame, filtered_frame, meta = await store.context(
        user_id,
        dataset_id,
        start=start,
        end=end,
        filters={"region": region, "category": category},
    )

    if filtered_frame.empty:
        raise HTTPException(status_code=400, detail="No records found for the selected filters.")

    availability = meta.get("available", {})
    if not isinstance(availability, dict) or "revenue" not in availability:
        raise HTTPException(status_code=500, detail="Metric availability could not be resolved.")

    report_ds = dict(ds)
    report_ds["name"] = ds.get("filename", "Uploaded dataset")
    report_ds["source_file"] = ds.get("filename", "Uploaded dataset")
    report_ds["source_type"] = ds.get("kind", "")
    report_ds.setdefault("currency", "INR")

    filters = {
        "start": start,
        "end": end,
        "region": region,
        "category": category,
    }

    try:
        pdf_bytes = report_service.build(
            report_type,
            report_ds,
            filtered_frame,
            availability,
            meta,
            filters,
            "SaarthiAI Dashboard",
        )
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"PDF generation failed: {type(exc).__name__}. Check server logs.",
        ) from exc

    stem = Path(str(ds.get("filename") or "dataset")).stem
    safe_stem = "".join(ch for ch in stem if ch.isalnum() or ch in ("-", "_"))[:50]
    filename = f"saarthiai_{safe_stem or 'dataset'}_{report_type}.pdf"

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )


@app.post("/api/upload")
async def upload_dataset(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    sheet: str | None = Form(None),
):
    user_id = request.cookies.get("saarthi_session")
    if not user_id:
        user_id = secrets.token_urlsafe(32)

    response.set_cookie(
        key="saarthi_session",
        value=user_id,
        max_age=60 * 60 * 24 * 30,
        httponly=True,
        secure=request.url.scheme == "https",
        samesite="lax",
    )

    data = await file.read(15 * 1024 * 1024 + 1)

    try:
        filename = ingest.safe_filename(file.filename or "upload")
        kind = ingest.detect_kind(filename, data)

        if kind not in ("csv", "xlsx"):
            raise HTTPException(
                status_code=400,
                detail="Currently upload CSV or XLSX files only."
            )

        ingest_meta = {}

        if kind == "csv":
            df, ingest_meta = ingest.parse_csv(data)
            selected_sheet = None

        else:
            sheets = ingest.list_sheets(data)
            sheet_names = [item["name"] for item in sheets]

            if sheet is None and len(sheets) > 1:
                return {
                    "status": "choose_sheet",
                    "filename": filename,
                    "sheets": make_json_safe(sheets),
                }

            selected_sheet = sheet or sheet_names[0]

            if selected_sheet not in sheet_names:
                raise HTTPException(
                    status_code=400,
                    detail="Selected Excel sheet does not exist."
                )

            df = ingest.parse_sheet(data, selected_sheet)

        if len(df) > 500000:
            raise HTTPException(
                status_code=400,
                detail="Dataset exceeds the 500,000-row limit."
            )

        initial_profile = profiling.profile(df)
        types = initial_profile.get("types", {})

        clean_df, cleaning_log = profiling.clean(df, types)
        profile = profiling.profile(clean_df)

        detected_mapping = profiling.suggest_mapping(
            clean_df,
            profile.get("types", {})
        )

        mapping = {
            role: item["column"]
            for role, item in detected_mapping.items()
            if item.get("column")
        }

        dataset_id = str(uuid.uuid4())

        original_blob = await store.put_blob(
            user_id, data, "original"
        )

        clean_blob = await store.put_blob(
            user_id, store.df_bytes(clean_df), "clean"
        )

        await db.datasets.insert_one({
            "id": dataset_id,
            "user_id": user_id,
            "filename": filename,
            "kind": kind,
            "original_blob": original_blob,
            "clean_blob": clean_blob,
            "mapping": mapping,
            "detected_mapping": detected_mapping,
            "profile": profile,
            "types": profile.get("types", {}),
            "rows": int(clean_df.shape[0]),
            "columns": int(clean_df.shape[1]),
            "column_names": list(clean_df.columns),
            "created_at": pd.Timestamp.utcnow().isoformat(),
            "version": 1,
            "sheet": selected_sheet,
            "ingest_meta": ingest_meta,
            "cleaning_log": cleaning_log,
        })

        preview = (
            clean_df.head(10)
            .astype(object)
            .where(pd.notna(clean_df.head(10)), None)
            .to_dict(orient="records")
        )

        return make_json_safe({
            "status": "success",
            "dataset_id": dataset_id,
            "dataset_name": filename,
            "sheet": selected_sheet,
            "rows": int(clean_df.shape[0]),
            "columns": int(clean_df.shape[1]),
            "column_names": list(clean_df.columns),
            "quality_score": profile.get("quality", {}).get("score"),
            "profile": profile,
            "mapping": detected_mapping,
            "preview": preview,
            "cleaning_log": cleaning_log,
        })

    except ingest.IngestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/demo")
async def demo_dashboard():
    try:
        return make_json_safe(get_demo_data())
    except Exception as exc:
        return {
            "status": "error",
            "message": str(exc),
            "hint": "Check the demo and profiling service imports."
        }


@app.get("/api/dataset/{dataset_id}")
async def uploaded_dataset_details(dataset_id: str, request: Request):
    user_id = request.cookies.get("saarthi_session")
    if not user_id:
        raise HTTPException(status_code=401, detail="Upload a dataset first.")

    ds = await store.get_dataset(user_id, dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    df = await store.load_clean(user_id, ds)
    preview_df = df.head(10)
    preview = preview_df.astype(object).where(
        pd.notna(preview_df), None
    ).to_dict(orient="records")

    profile = ds.get("profile", {})
    return make_json_safe({
        "status": "success",
        "dataset_name": ds.get("filename", "Uploaded dataset"),
        "rows": int(ds.get("rows", len(df))),
        "columns": int(ds.get("columns", len(df.columns))),
        "column_names": list(df.columns),
        "quality_score": profile.get("quality", {}).get("score"),
        "mapping": ds.get("detected_mapping", {}),
        "preview": preview
    })


@app.get("/api/analytics/demo")
async def demo_analytics(
    request: Request,
    dataset_id: str | None = None,
    start: str | None = None,
    end: str | None = None,
    region: str | None = None,
    category: str | None = None
):
    try:
        if dataset_id:
            user_id = request.cookies.get("saarthi_session")
            if not user_id:
                raise HTTPException(
                    status_code=401,
                    detail="Upload a dataset in this browser session first."
                )

            ds, financial_frame, filtered_frame, meta = await store.context(
                user_id,
                dataset_id,
                start=start,
                end=end,
                filters={
                    "region": region,
                    "category": category
                }
            )
            availability = meta.get("available", {})
            dataset_name = ds.get("filename", "Uploaded dataset")

        else:
            frame = demo.generate(seed=7)
            profile = profiling.profile(frame)
            detected = profiling.suggest_mapping(
                frame, profile.get("types", {})
            )

            mapping = {
                role: item["column"]
                for role, item in detected.items()
                if isinstance(item, dict) and item.get("column")
            }

            financial_frame, available = A.build_frame(frame, mapping)

            availability = available
            if isinstance(available, dict) and "revenue" not in available:
                for key in ("available", "availability", "metrics", "fields"):
                    nested = available.get(key)
                    if isinstance(nested, dict) and "revenue" in nested:
                        availability = nested
                        break

            dataset_name = "SaarthiAI Synthetic Business Dataset"

            filtered_frame = A.apply_filters(
                financial_frame,
                start=start,
                end=end,
                filters={
                    "region": region,
                    "category": category
                }
            )

        if not isinstance(availability, dict) or "revenue" not in availability:
            raise ValueError(
                "Could not resolve metric availability flags. "
                f"Returned keys: {list(availability.keys()) if isinstance(availability, dict) else type(availability).__name__}"
            )

        if filtered_frame.empty:
            return {
                "status": "error",
                "message": "No records found for the selected filters."
            }

        kpis = A.kpis(filtered_frame, availability, start, end)
        trend = A.timeseries(filtered_frame, availability, "month")
        category_data = A.breakdown(filtered_frame, availability, "category")
        region_data = A.breakdown(filtered_frame, availability, "region")
        channel = A.breakdown(filtered_frame, availability, "channel")
        product = A.breakdown(filtered_frame, availability, "product")

        losses = I.loss_investigation(
            filtered_frame, availability, "INR"
        )
        summary = I.executive_summary(
            filtered_frame, availability, "INR", kpis
        )

        filter_options = {
            "regions": sorted(
                str(x) for x in financial_frame["region"].dropna().unique()
            ) if "region" in financial_frame else [],
            "categories": sorted(
                str(x) for x in financial_frame["category"].dropna().unique()
            ) if "category" in financial_frame else [],
            "min_date": (
                financial_frame["date"].min().date().isoformat()
                if "date" in financial_frame and not financial_frame.empty
                else None
            ),
            "max_date": (
                financial_frame["date"].max().date().isoformat()
                if "date" in financial_frame and not financial_frame.empty
                else None
            )
        }

        return make_json_safe({
            "status": "success",
            "dataset": dataset_name,
            "filtered_rows": int(len(filtered_frame)),
            "filter_options": filter_options,
            "applied_filters": {
                "start": start,
                "end": end,
                "region": region,
                "category": category
            },
            "available_metrics": availability,
            "kpis": kpis,
            "monthly_trend": trend,
            "category_performance": category_data,
            "region_performance": region_data,
            "channel_performance": channel,
            "product_performance": product,
            "loss_investigation": losses,
            "executive_summary": summary
        })

    except Exception as exc:
        traceback.print_exc()
        return {
            "status": "error",
            "message": str(exc),
            "type": type(exc).__name__
        }




@app.get("/api/forecast")
async def uploaded_dataset_forecast(
    request: Request,
    dataset_id: str,
    metric: str = "revenue",
    horizon: int = 3,
):
    user_id = request.cookies.get("saarthi_session")
    if not user_id:
        raise HTTPException(status_code=401, detail="Session not found.")

    if metric not in ("revenue", "quantity", "orders", "expense"):
        raise HTTPException(status_code=400, detail="Unsupported forecast metric.")

    if not 1 <= horizon <= 12:
        raise HTTPException(status_code=400, detail="Horizon must be between 1 and 12.")

    ds, full_frame, filtered_frame, meta = await store.context(
        user_id, dataset_id, filters={}
    )

    availability = meta.get("available", {})
    availability_key = "orders" if metric == "orders" else metric

    if not availability.get(availability_key):
        raise HTTPException(
            status_code=400,
            detail=f"{metric} is not available in this dataset."
        )

    if filtered_frame.empty:
        raise HTTPException(status_code=400, detail="Dataset has no usable records.")

    result = ml.forecast(filtered_frame, metric, horizon, "month")

    if not result.get("ok"):
        return make_json_safe({
            "status": "insufficient_data",
            "dataset_name": ds.get("filename", "Uploaded dataset"),
            "rows": len(filtered_frame),
            **result,
        })

    return make_json_safe({
        "status": "success",
        "dataset_name": ds.get("filename", "Uploaded dataset"),
        "rows": len(filtered_frame),
        **result,
    })

@app.get("/api/history")
async def get_analysis_history(request: Request):
    user_id = request.cookies.get("saarthi_session")
    if not user_id:
        raise HTTPException(status_code=401, detail="Session not found.")
    records = await db.analysis_history.find({"user_id": user_id}).to_list(500)
    records.sort(key=lambda item: item.get("created_at", 0), reverse=True)
    return make_json_safe({
        "status": "success",
        "history": records[:50]
    })


@app.post("/api/ai/ask")
async def ai_ask(request: Request):
    request_started = time.perf_counter()
    created_at = time.time()
    execution_trace = []
    try:
        body = await request.json()

        question = str(body.get("question") or "").strip()
        if not question:
            raise HTTPException(status_code=400, detail="Please enter a question.")

        if len(question) > 1000:
            raise HTTPException(status_code=400, detail="Question must be under 1000 characters.")

        filters = body.get("filters") or {}
        start = filters.get("start") or None
        end = filters.get("end") or None
        region = filters.get("region") or None
        category = filters.get("category") or None

        # Load uploaded dataset when selected; otherwise use demo data.
        dataset_id = body.get("dataset_id")
        dataset_profile = {}

        if dataset_id:
            user_id = request.cookies.get("saarthi_session")
            if not user_id:
                raise HTTPException(status_code=401, detail="Upload a dataset first.")

            ds, full_frame, filtered_frame, meta = await store.context(
                user_id,
                dataset_id,
                start=start,
                end=end,
                filters={"region": region, "category": category}
            )

            if not ds:
                raise HTTPException(status_code=404, detail="Dataset not found.")

            mapping = ds.get("mapping", {})
            availability = meta.get("available", {})
            dataset_profile = ds.get("profile", {})
            dataset_label = ds.get("filename", "Uploaded dataset")

        else:
            frame = demo.generate(seed=7)
            profile = profiling.profile(frame)
            detected = profiling.suggest_mapping(frame, profile.get("types", {}))

            mapping = {
                role: item["column"]
                for role, item in detected.items()
                if isinstance(item, dict) and item.get("column")
            }

            financial_frame, available = A.build_frame(frame, mapping)

            availability = available
            if isinstance(available, dict) and "revenue" not in available:
                for key in ("available", "availability", "metrics", "fields"):
                    nested = available.get(key)
                    if isinstance(nested, dict) and "revenue" in nested:
                        availability = nested
                        break

            filtered_frame = A.apply_filters(
                financial_frame,
                start=start,
                end=end,
                filters={"region": region, "category": category}
            )

            dataset_meta = get_demo_data()
            dataset_profile = dataset_meta.get("profile", {})
            dataset_label = "SaarthiAI Synthetic Business Dataset"

        if not isinstance(availability, dict) or "revenue" not in availability:
            raise ValueError("Could not resolve analytical metric availability.")

        if filtered_frame.empty:
            raise HTTPException(
                status_code=400,
                detail="No records found for the current dashboard filters."
            )

        # Context required by the existing allowlisted agent tools.
        ctx = {
            "start": start,
            "end": end,
            "currency": "INR",
            "dataset": {
                "name": dataset_label,
                "profile": dataset_profile
            }
        }

        session = "saarthi-demo-" + str(body.get("session_id") or "dashboard")[:80]

        plan, planner = await AI.plan(
            question,
            mapping,
            availability,
            session
        )

        tool_results = []

        for item in plan.get("tools", [])[:5]:
            if not isinstance(item, dict):
                continue

            tool_name = item.get("name")
            if not isinstance(tool_name, str) or not tool_name:
                continue

            tool_args = item.get("args") or {}
            if not isinstance(tool_args, dict):
                tool_args = {}

            agent_name = agents.get_agent_for_tool(tool_name)
            tool_started = time.perf_counter()

            try:
                result = agents.run_tool(
                    tool_name,
                    tool_args,
                    filtered_frame,
                    availability,
                    ctx
                )

                tool_duration = round(
                    (time.perf_counter() - tool_started) * 1000, 2
                )
                tool_failed = (
                    isinstance(result, dict)
                    and bool(result.get("error"))
                )

                execution_trace.append({
                    "agent": agent_name,
                    "tool": tool_name,
                    "status": "failed" if tool_failed else "completed",
                    "duration_ms": tool_duration,
                    **(
                        {"error": str(result.get("error"))[:180]}
                        if tool_failed else {}
                    )
                })

                tool_results.append({
                    "tool": tool_name,
                    "result": make_json_safe(result)
                })

            except Exception as tool_error:
                tool_duration = round(
                    (time.perf_counter() - tool_started) * 1000, 2
                )
                error_message = (
                    f"{type(tool_error).__name__}: {str(tool_error)[:180]}"
                )

                execution_trace.append({
                    "agent": agent_name,
                    "tool": tool_name,
                    "status": "failed",
                    "duration_ms": tool_duration,
                    "error": error_message
                })

                tool_results.append({
                    "tool": tool_name,
                    "result": {"error": error_message}
                })

        analysis_status = (
            "partial"
            if any(step["status"] == "failed" for step in execution_trace)
            else "completed"
        )

        if plan.get("search_documents"):
            tool_results.append({
                "tool": "document_search",
                "result": {
                    "notice": "Document search is not connected to the synthetic demo dataset."
                }
            })

        history = body.get("history") or []
        if not isinstance(history, list):
            history = []

        history = [
            {
                "role": str(item.get("role", "")),
                "content": str(item.get("content", ""))[:1000]
            }
            for item in history[-6:]
            if isinstance(item, dict)
            and item.get("role") in ("user", "assistant")
        ]

        if plan.get("unanswerable") and not tool_results:
            answer = str(plan["unanswerable"])
        else:
            answer_parts = []

            async for chunk in AI.explain_stream(
                question,
                tool_results,
                [],
                "INR",
                history,
                session + "-answer"
            ):
                answer_parts.append(chunk)

            answer = "".join(answer_parts).strip()

        total_duration = round((time.perf_counter() - request_started) * 1000, 2)
        history_user_id = request.cookies.get("saarthi_session")
        history_record = None
        if history_user_id:
            history_record = {
            "history_id": str(uuid.uuid4()),
            "user_id": history_user_id,
            "dataset_id": dataset_id,
            "dataset_name": str(dataset_id or "Demo dataset"),
            "question": question,
            "answer": answer,
            "intent": plan.get("intent"),
            "tools_used": [item["tool"] for item in tool_results],
            "execution_trace": execution_trace,
            "filtered_rows": int(len(filtered_frame)),
            "filters": {
                "start": start,
                "end": end,
                "region": region,
                "category": category
            },
            "duration_ms": total_duration,
            "status": analysis_status,
            "created_at": created_at
        }
        if history_record:
            await db.analysis_history.insert_one(history_record)

        return make_json_safe({
            "status": "success",
            "analysis_status": analysis_status,
            "answer": answer,
            "intent": plan.get("intent"),
            "planner": planner,
            "tools_used": [item["tool"] for item in tool_results],
            "tool_results": tool_results,
            "execution_trace": execution_trace,
            "history_id": history_record["history_id"] if history_record else None,
            "duration_ms": total_duration,
            "filtered_rows": int(len(filtered_frame)),
            "applied_filters": {
                "start": start,
                "end": end,
                "region": region,
                "category": category
            }
        })

    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"AI Analyst failed: {type(exc).__name__}: {str(exc)[:250]}"
        )

DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SaarthiAI | Business Intelligence</title>
<style>
:root {
  --bg:#f4f6fb; --card:#fff; --ink:#17233c;
  --muted:#78849a; --blue:#4968df; --line:#e8ecf3;
}
* { box-sizing:border-box; }
body {
  margin:0; font-family:Inter,Segoe UI,Arial,sans-serif;
  background:var(--bg); color:var(--ink);
}
.layout { display:flex; min-height:100vh; }
.sidebar {
  position:fixed; top:0; left:0; bottom:0;
  width:235px; background:#101b33; color:white;
  padding:28px 20px; flex-shrink:0;
  overflow-y:auto; z-index:1000;
}
.brand { font-size:23px; font-weight:800; margin-bottom:42px; }
.brand span { color:#83a0ff; }
.nav { padding:13px 14px; margin:7px 0; border-radius:9px; color:#c4cde0; }
.nav.active { background:#293b65; color:white; }
.main { padding:34px; width:calc(100% - 235px); min-width:0; margin-left:235px; }
.top { display:flex; justify-content:space-between; align-items:center; gap:15px; }
h1 { margin:0; font-size:27px; }
.sub { color:var(--muted); margin-top:8px; }
.status { color:#16875c; background:#e4f7ee; padding:9px 13px; border-radius:20px; font-size:12px; }
.cards { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:17px; margin:28px 0; }
.card,.panel { background:var(--card); border:1px solid var(--line); border-radius:15px; padding:21px; }
.card small { color:var(--muted); }
.value { font-size:29px; font-weight:750; margin-top:12px; }

/* Financial KPI card overflow fix */
.cards .card {
    min-width: 0;
    overflow: hidden;
}

.cards .value {
    font-size: clamp(16px, 1.65vw, 23px);
    line-height: 1.2;
    overflow-wrap: anywhere;
    letter-spacing: -0.45px;
}
.panel { margin-bottom:20px; overflow:auto; }
.panel h2 { font-size:17px; margin:0 0 17px; }
table { border-collapse:collapse; width:100%; font-size:13px; }
th,td { text-align:left; padding:12px; border-bottom:1px solid var(--line); white-space:nowrap; }
th { color:var(--muted); background:#f8f9fc; }
.mapping { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; }
.mapitem { padding:13px; background:#f7f8fc; border-radius:9px; font-size:13px; }
.mapitem b { display:block; margin-bottom:6px; }
.muted { color:var(--muted); }
#error { color:#bd3434; margin-top:15px; }
@media(max-width:900px) {
 .sidebar { width:180px; }
 .main { width:calc(100% - 180px); margin-left:180px; }
 .cards { grid-template-columns:repeat(2,minmax(0,1fr)); }
 .mapping { grid-template-columns:repeat(2,minmax(0,1fr)); }
}
@media(max-width:600px) {
 .sidebar { display:none; }
 .main { padding:20px 14px; width:100%; margin-left:0; }
 .cards { grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px; }
 .card { padding:15px; }
 .value { font-size:23px; }
 .mapping { grid-template-columns:1fr; }
 .top { align-items:flex-start; flex-direction:column; }
}
</style>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
</head>
<body>
<div class="layout">
 <aside class="sidebar">
  <div class="brand">Saarthi<span>AI</span></div>
  <div class="nav active">Overview</div>
  <div class="nav">Data Explorer</div>
  <div class="nav">AI Analyst</div>
  <div class="nav">Forecasting</div>
  <div class="nav">Insights</div>
  <a class="nav" href="#reports-panel" style="text-decoration:none;display:block;">Reports</a>
  <div class="nav" id="history-nav" role="button" tabindex="0">History</div>
 </aside>
 <main class="main">
  <div class="top">
   <div>
    <h1>Business Intelligence</h1>
    <div class="sub">From raw data to intelligent decisions.</div>
   </div>
   <div class="status">DEMO ENVIRONMENT</div>
  </div>
  <div id="error"></div>
  <section class="cards">
   <div class="card"><small>Dataset rows</small><div class="value" id="rows">Loading...</div></div>
   <div class="card"><small>Columns</small><div class="value" id="columns">Loading...</div></div>
   <div class="card"><small>Data quality</small><div class="value" id="quality">Loading...</div></div>
   <div class="card"><small>Mapped fields</small><div class="value" id="mapped">Loading...</div></div>
  </section>
  <section class="panel">
   <h2>Financial Performance</h2>

   <div style="display:flex;flex-wrap:wrap;gap:14px;align-items:end;margin:18px 0;padding:16px;border-radius:12px;">
    <div><label for="filter-start">Start Date</label><input type="date" id="filter-start" style="display:block;padding:9px;"></div>
    <div><label for="filter-end">End Date</label><input type="date" id="filter-end" style="display:block;padding:9px;"></div>
    <div><label for="filter-region">Region</label><select id="filter-region" style="display:block;padding:9px;min-width:140px;"><option value="">All Regions</option></select></div>
    <div><label for="filter-category">Category</label><select id="filter-category" style="display:block;padding:9px;min-width:150px;"><option value="">All Categories</option></select></div>
    <button onclick="applyFinancialFilters()" style="padding:10px 18px;background:#6366f1;color:white;border:0;border-radius:7px;cursor:pointer;">Apply Filters</button>
    <button onclick="resetFinancialFilters()" style="padding:10px 18px;border-radius:7px;cursor:pointer;">Reset</button>
   </div>

   <div id="filter-status" style="margin-bottom:14px;font-size:13px;"></div>

   <div class="cards" id="financial-cards">
    <div class="card">Loading financial KPIs...</div>
   </div>
  </section>
  <section class="panel">
   
<section class="panel" id="history-panel" style="margin-bottom:24px;">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
        <div>
            <h2 style="margin:0 0 6px;">Analysis History</h2>
            <p style="margin:0;color:var(--muted,#94a3b8);">Your saved AI analyses and actual tool execution traces.</p>
        </div>
        <button type="button" id="history-refresh"
            style="padding:9px 14px;border:1px solid var(--border,#334155);border-radius:9px;background:transparent;color:inherit;cursor:pointer;">
            Refresh History
        </button>
    </div>
    <div id="history-status" style="margin-top:16px;color:var(--muted,#94a3b8);">Open History to load saved analyses.</div>
    <div id="history-list" style="display:grid;gap:12px;margin-top:12px;"></div>
</section>

<section class="panel" id="ai-analyst-panel">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
    <div>
      <h2 style="margin-bottom:5px;">AI Business Analyst</h2>
      <div class="muted" style="font-size:13px;">Ask questions about your business performance and get evidence-based insights.</div>
    </div>
    <span class="status">Local AI Agents Active</span>
  </div>

  <div id="ai-chat-messages"
       role="log"
       aria-live="polite"
       style="min-height:180px;max-height:440px;overflow-y:auto;padding:15px;background:var(--bg,#f7f8fc);border-radius:12px;margin:18px 0;">
    <div style="padding:13px;background:var(--card);border:1px solid var(--line);border-radius:10px;max-width:90%;">
      <strong>SaarthiAI</strong>
      <p style="margin:7px 0 0;">Hello! I can analyze revenue, profit, losses, product performance and business recommendations. What would you like to know?</p>
    </div>
  </div>

  <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:15px;">
    <button type="button" class="ai-suggestion" data-question="Analyze the business performance and give me recommendations.">Business analysis</button>
    <button type="button" class="ai-suggestion" data-question="Which products and categories are operating at a loss?">Loss analysis</button>
    <button type="button" class="ai-suggestion" data-question="Analyze revenue trends and identify important changes.">Revenue trends</button>
    <button type="button" class="ai-suggestion" data-question="Detect unusual patterns and anomalies in the business data.">Detect anomalies</button>
    <button type="button" class="ai-suggestion" data-question="Forecast future business performance.">Forecast</button>
  </div>

  <form id="ai-chat-form" style="display:flex;gap:10px;align-items:center;">
    <input id="ai-chat-input"
           type="text"
           maxlength="1000"
           placeholder="Ask anything about your business data..."
           autocomplete="off"
           required
           style="flex:1;min-width:0;padding:13px;border:1px solid var(--line);border-radius:9px;background:var(--card);color:inherit;">
    <button id="ai-send-button" type="submit"
            style="padding:13px 22px;background:#6366f1;color:white;border:0;border-radius:9px;cursor:pointer;">
      Send
    </button>
  </form>
  <div id="ai-chat-status" class="muted" style="font-size:12px;margin-top:10px;" aria-live="polite">
    Powered by SaarthiAI local analytical agents.
  </div>
</section>

   <h2>Monthly Revenue & Profit Trend</h2>
   <div class="chart-wrap" style="height:320px; margin-bottom:22px;">
    <canvas id="revenue-trend-chart"></canvas>
   </div>
   <div id="trend-table" class="muted">Loading trend...</div>
  </section>
  <section class="panel">
   <h2>Category Profitability</h2>
   <div class="chart-wrap" style="height:320px; margin-bottom:22px;">
    <canvas id="category-profit-chart"></canvas>
   </div>
   <div id="category-table" class="muted">Loading categories...</div>
  </section>
  <section class="panel">
   <h2>Regional Performance</h2>
   <div style="height:320px"><canvas id="region-chart"></canvas></div>
  </section>
  <section class="panel">
   <h2>Sales Channel Contribution</h2>
   <div id="channel-chart-container" style="height:320px">
    <canvas id="channel-chart"></canvas>
   </div>
  </section>
  <section class="panel">
   <h2>Top 10 Sub-Categories by Gross Profit</h2>
   <div style="height:380px"><canvas id="product-chart"></canvas></div>
  </section>
  <section class="panel">
   <h2>Monthly Order Volume</h2>
   <div style="height:320px"><canvas id="orders-chart"></canvas></div>
  </section>
  <section class="panel">
   <h2>Business Risk Investigation</h2>
   <div id="business-risks" class="muted">Loading insights...</div>
  </section>
  <section class="panel" id="reports-panel">
   <h2>Reports</h2>
   <p class="muted">Generate downloadable PDF reports using your uploaded dataset and current dashboard filters.</p>
   <div style="display:flex;gap:12px;flex-wrap:wrap;align-items:center;">
    <select id="report-type" style="padding:10px;min-width:240px;border:1px solid var(--line);border-radius:8px;">
     <option value="executive">Executive Business Report</option>
     <option value="revenue_profit">Revenue &amp; Profit Report</option>
     <option value="data_quality">Data Quality Report</option>
     <option value="forecasting">Forecasting Report</option>
     <option value="anomaly">Anomaly Report</option>
     <option value="complete">Complete Business Intelligence Report</option>
    </select>
    <button type="button" id="generate-report-button" onclick="generateReport()"
            style="padding:11px 20px;background:#6366f1;color:white;border:0;border-radius:8px;cursor:pointer;">
     Generate &amp; Download PDF
    </button>
   </div>
   <div id="report-status" class="muted" style="margin-top:12px;" aria-live="polite"></div>
  </section>

  <section class="panel">
   <h2>Upload your business dataset</h2>
   <p class="muted">Upload a CSV or Excel (.xlsx) file to analyze your own data.</p>
   <div style="display:flex;gap:12px;flex-wrap:wrap;align-items:center;">
    <input type="file" id="dataset-file" accept=".csv,.xlsx"
           style="max-width:100%;padding:10px;border:1px solid var(--line);border-radius:8px;">
    <button type="button" id="upload-button" onclick="uploadDataset()"
            style="padding:11px 20px;background:#6366f1;color:white;border:0;border-radius:8px;cursor:pointer;">
      Upload dataset
    </button>
   </div>
   <div id="sheet-picker" style="display:none;margin-top:12px;">
    <label for="sheet-select">Choose Excel sheet:</label>
    <select id="sheet-select" style="padding:10px;margin:8px;">
    </select>
    <button type="button" onclick="uploadDataset(true)">Import selected sheet</button>
   </div>
   <div id="upload-status" class="muted" style="margin-top:12px;" aria-live="polite"></div>
  </section>
  <section class="panel">
   <h2>Detected business fields</h2>
   <div class="mapping" id="mapping"><span class="muted">Loading...</span></div>
  </section>
  <section class="panel">
   <h2>Dataset preview</h2>
   <div id="preview" class="muted">Loading demo dataset...</div>
  </section>
  <div class="muted" id="dataset-name"></div>
 </main>
</div>
<script>
let activeDatasetId = localStorage.getItem('saarthiDatasetId') || '';
let pendingUploadFile = null;


async function generateReport() {
 const button = document.getElementById('generate-report-button');
 const status = document.getElementById('report-status');
 const reportType = document.getElementById('report-type').value;

 if (!activeDatasetId) {
  status.textContent = 'Please upload a dataset before generating a report.';
  return;
 }

 const params = new URLSearchParams();
 params.set('dataset_id', activeDatasetId);
 params.set('report_type', reportType);

 const start = document.getElementById('filter-start').value;
 const end = document.getElementById('filter-end').value;
 const region = document.getElementById('filter-region').value;
 const category = document.getElementById('filter-category').value;

 if (start) params.set('start', start);
 if (end) params.set('end', end);
 if (region) params.set('region', region);
 if (category) params.set('category', category);

 button.disabled = true;
 button.textContent = 'Generating PDF...';
 status.textContent = 'Generating report from dataset analytics...';

 try {
  const response = await fetch('/api/report?' + params.toString());

  if (!response.ok) {
   const errorData = await response.json().catch(() => ({}));
   throw new Error(errorData.detail || errorData.message || 'Report generation failed.');
  }

  const blob = await response.blob();

  if (!blob.size || blob.type !== 'application/pdf') {
   throw new Error('Server did not return a valid PDF file.');
  }

  const url = window.URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = 'saarthiai-' + reportType + '-report.pdf';
  document.body.appendChild(link);
  link.click();
  link.remove();

  window.setTimeout(() => window.URL.revokeObjectURL(url), 1500);

  status.textContent = 'PDF generated successfully. File size: ' +
   (blob.size / 1024).toFixed(1) + ' KB.';
 } catch (error) {
  status.textContent = 'Report error: ' + error.message;
 } finally {
  button.disabled = false;
  button.textContent = 'Generate & Download PDF';
 }
}

async function uploadDataset(importSelectedSheet = false) {
 const fileInput = document.getElementById('dataset-file');
 const status = document.getElementById('upload-status');
 const button = document.getElementById('upload-button');

 if (!importSelectedSheet) {
  pendingUploadFile = fileInput.files[0];
 }
 if (!pendingUploadFile) {
  status.textContent = 'Please select a CSV or XLSX file first.';
  return;
 }

 const formData = new FormData();
 formData.append('file', pendingUploadFile);

 if (importSelectedSheet) {
  formData.append('sheet', document.getElementById('sheet-select').value);
 }

 status.textContent = 'Uploading and analyzing dataset...';
 button.disabled = true;

 try {
  const response = await fetch('/api/upload', {
   method: 'POST',
   body: formData
  });
  const data = await response.json();

  if (!response.ok) {
   throw new Error(data.detail || data.message || 'Upload failed');
  }

  if (data.status === 'choose_sheet') {
   const picker = document.getElementById('sheet-picker');
   const select = document.getElementById('sheet-select');
   select.innerHTML = (data.sheets || []).map(
    item => `<option value="${safe(item.name)}">${safe(item.name)} (${item.rows} rows)</option>`
   ).join('');
   picker.style.display = 'block';
   status.textContent = 'Excel file detected. Select a sheet and import it.';
   return;
  }

  if (data.status !== 'success') {
   throw new Error(data.detail || 'Dataset processing failed');
  }

  activeDatasetId = data.dataset_id;
  localStorage.setItem('saarthiDatasetId', activeDatasetId);
  document.getElementById('sheet-picker').style.display = 'none';
  status.textContent = `Successfully uploaded ${data.dataset_name} (${data.rows} rows, ${data.columns} columns).`;

  await loadDashboard();
  await loadFinancialAnalytics();

 } catch (error) {
  status.textContent = 'Upload error: ' + error.message;
 } finally {
  button.disabled = false;
 }
}

async function loadDashboard() {
 try {
  const dashboardUrl = activeDatasetId
    ? '/api/dataset/' + encodeURIComponent(activeDatasetId)
    : '/api/demo';
  const response = await fetch(dashboardUrl);
  const data = await response.json();
  if (!response.ok || data.status === 'error') throw new Error(data.message || 'API error');

  document.getElementById('rows').textContent = Number(data.rows).toLocaleString();
  document.getElementById('columns').textContent = data.columns;
  const qualityScore = Number(data.quality_score);
  document.getElementById('quality').textContent =
    Number.isFinite(qualityScore) ? qualityScore.toFixed(1) + '%' : 'N/A';

  const mappings = data.mapping || {};
  const entries = Object.entries(mappings).filter(([key, value]) => value && value.column);
  document.getElementById('mapped').textContent = entries.length;

  document.getElementById('mapping').innerHTML = entries.map(([role, value]) =>
    `<div class="mapitem"><b>${role.replaceAll('_',' ')}</b>
    <span>${value.column}</span>
    <div class="muted">Confidence: ${value.confidence ?? 'N/A'}</div></div>`
  ).join('') || '<span class="muted">No business fields detected.</span>';

  const columns = data.column_names || [];
  const rows = data.preview || [];
  let html = '<table><thead><tr>' + columns.map(c => `<th>${c}</th>`).join('') +
    '</tr></thead><tbody>';
  rows.forEach(row => {
    html += '<tr>' + columns.map(c => `<td>${row[c] ?? ''}</td>`).join('') + '</tr>';
  });
  html += '</tbody></table>';
  document.getElementById('preview').innerHTML = html;
  document.getElementById('dataset-name').textContent = data.dataset_name;
 } catch (error) {
  document.getElementById('error').textContent = 'Dashboard error: ' + error.message;
  document.getElementById('preview').textContent = 'Could not load the demo dataset.';
 }
}

function money(value) {
 return value == null ? 'Unavailable' :
  '\u20B9' + Number(value).toLocaleString('en-IN', {maximumFractionDigits:2});
}

function safe(value) {
 const node = document.createElement('span');
 node.textContent = value == null ? '' : String(value);
 return node.innerHTML;
}

const financialCharts = {};

function renderFinancialChart(id, config) {
 if (financialCharts[id]) financialCharts[id].destroy();
 financialCharts[id] = new Chart(document.getElementById(id), config);
}

async function applyFinancialFilters() {
 await loadFinancialAnalytics();
}

async function resetFinancialFilters() {
 document.getElementById('filter-start').value = '';
 document.getElementById('filter-end').value = '';
 document.getElementById('filter-region').value = '';
 document.getElementById('filter-category').value = '';
 await loadFinancialAnalytics();
}

async function loadFinancialAnalytics() {
 try {
  const params = new URLSearchParams();
  const start = document.getElementById('filter-start').value;
  const end = document.getElementById('filter-end').value;
  const region = document.getElementById('filter-region').value;
  const category = document.getElementById('filter-category').value;

  if (start) params.set('start', start);
  if (end) params.set('end', end);
  if (region) params.set('region', region);
  if (category) params.set('category', category);

  if (activeDatasetId) params.set('dataset_id', activeDatasetId);

  const query = params.toString();
  const response = await fetch('/api/analytics/demo' + (query ? '?' + query : ''));
  const data = await response.json();
    if (!response.ok || data.status !== 'success') {
   throw new Error(data.message || 'Analytics API failed');
  }

  const options = data.filter_options || {};
  const regionSelect = document.getElementById('filter-region');
  const categorySelect = document.getElementById('filter-category');

  const selectedRegion = regionSelect.value;
  const selectedCategory = categorySelect.value;

  regionSelect.innerHTML = '<option value="">All Regions</option>' +
   (options.regions || []).map(x => `<option value="${safe(x)}">${safe(x)}</option>`).join('');

  categorySelect.innerHTML = '<option value="">All Categories</option>' +
   (options.categories || []).map(x => `<option value="${safe(x)}">${safe(x)}</option>`).join('');

  regionSelect.value = selectedRegion;
  categorySelect.value = selectedCategory;

  if (options.min_date) {
   document.getElementById('filter-start').min = options.min_date;
   document.getElementById('filter-end').min = options.min_date;
  }
  if (options.max_date) {
   document.getElementById('filter-start').max = options.max_date;
   document.getElementById('filter-end').max = options.max_date;
  }

  const activeFilters = [];
  if (start) activeFilters.push('From: ' + start);
  if (end) activeFilters.push('To: ' + end);
  if (region) activeFilters.push('Region: ' + region);
  if (category) activeFilters.push('Category: ' + category);

  document.getElementById('filter-status').textContent =
   'Showing ' + Number(data.filtered_rows).toLocaleString('en-IN') +
   ' records' + (activeFilters.length ? ' | ' + activeFilters.join(' | ') : ' | All records');
  const cards = data.kpis.cards || [];
  document.getElementById('financial-cards').innerHTML =
   cards.map(k => {
    const value = k.available
     ? (k.unit === 'money' ? money(k.value) :
        k.unit === 'pct' ? Number(k.value).toFixed(2) + '%' :
        Number(k.value).toLocaleString('en-IN'))
     : 'Unavailable';
    return `<div class="card">
      <small>${safe(k.label)}</small>
      <div class="value">${safe(value)}</div>
      <small>${safe(k.explanation || k.reason || '')}</small>
     </div>`;
   }).join('');

  const trend = data.monthly_trend || [];

  // Monthly Revenue and Profit Line Chart
  renderFinancialChart('revenue-trend-chart', {
   type: 'line',
   data: {
    labels: trend.map(x => x.period),
    datasets: [
     {
      label: 'Revenue',
      data: trend.map(x => Number(x.revenue || 0)),
      borderColor: '#6366f1',
      backgroundColor: 'rgba(99,102,241,0.12)',
      fill: true,
      tension: 0.35
     },
     {
      label: 'Gross Profit',
      data: trend.map(x => Number(x.gross_profit || 0)),
      borderColor: '#06b6d4',
      backgroundColor: 'rgba(6,182,212,0.08)',
      tension: 0.35
     },
     {
      label: 'Net Profit',
      data: trend.map(x => Number(x.net_profit || 0)),
      borderColor: '#22c55e',
      backgroundColor: 'rgba(34,197,94,0.08)',
      tension: 0.35
     }
    ]
   },
   options: {
    responsive: true,
    maintainAspectRatio: false,
    interaction: { mode: 'index', intersect: false },
    plugins: {
     legend: { position: 'bottom' },
     tooltip: {
      callbacks: {
       label: context => context.dataset.label + ': ' + money(context.raw)
      }
     }
    },
    scales: {
     y: {
      ticks: {
       callback: value => 'INR ' + (value / 1000000).toFixed(1) + 'M'
      }
     }
    }
   }
  });
  document.getElementById('trend-table').innerHTML =
   '<table><thead><tr><th>Month</th><th>Revenue</th><th>Gross Profit</th><th>Net Profit</th><th>Orders</th></tr></thead><tbody>' +
   trend.map(x => `<tr>
    <td>${safe(x.period)}</td>
    <td>${money(x.revenue)}</td>
    <td>${money(x.gross_profit)}</td>
    <td>${money(x.net_profit)}</td>
    <td>${Number(x.orders || 0).toLocaleString('en-IN')}</td>
   </tr>`).join('') + '</tbody></table>';

  const categories = data.category_performance || [];

  // Category-wise Net Profit Bar Chart
  renderFinancialChart('category-profit-chart', {
   type: 'bar',
   data: {
    labels: categories.map(x => x.segment),
    datasets: [{
     label: 'Gross Profit',
     data: categories.map(x => Number(x.gross_profit || 0)),
     backgroundColor: categories.map(x =>
      Number(x.gross_profit || 0) < 0 ? '#ef4444' : '#22c55e'
     ),
     borderRadius: 7
    }]
   },
   options: {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
     legend: { display: false },
     tooltip: {
      callbacks: {
       label: context => 'Gross Profit: ' + money(context.raw)
      }
     }
    },
    scales: {
     y: {
      ticks: {
       callback: value => 'INR ' + (value / 1000000).toFixed(1) + 'M'
      }
     }
    }
   }
  });
  // Regional Revenue Chart
  const regions = data.region_performance || [];
  renderFinancialChart('region-chart', {
   type: 'bar',
   data: {
    labels: regions.map(x => x.segment),
    datasets: [{
     label: 'Revenue',
     data: regions.map(x => Number(x.revenue || 0)),
     backgroundColor: '#6366f1',
     borderRadius: 7
    }]
   },
   options: {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
     legend: { display: false },
     tooltip: { callbacks: {
      label: c => 'Revenue: ' + money(c.raw)
     }}
    },
    scales: { y: { ticks: {
     callback: v => 'INR ' + (v / 1000000).toFixed(1) + 'M'
    }}}
   }
  });

  // Sales Channel Doughnut Chart
  const channels = data.channel_performance || [];
  const channelContainer = document.getElementById('channel-chart-container');

  if (channels.length) {
   channelContainer.innerHTML = '<canvas id="channel-chart"></canvas>';
   renderFinancialChart('channel-chart', {
    type: 'doughnut',
    data: {
     labels: channels.map(x => x.segment),
     datasets: [{
      label: 'Revenue',
      data: channels.map(x => Number(x.revenue || 0)),
      backgroundColor: [
       '#6366f1', '#06b6d4', '#22c55e',
       '#f59e0b', '#ec4899', '#8b5cf6'
      ],
      borderWidth: 2
     }]
    },
    options: {
     responsive: true,
     maintainAspectRatio: false,
     plugins: {
      legend: { position: 'bottom' },
      tooltip: { callbacks: {
       label: c => c.label + ': ' + money(c.raw)
      }}
     }
    }
   });
  } else {
   channelContainer.innerHTML =
    '<div class="muted" style="padding:30px;text-align:center;">Sales channel data unavailable. This dataset does not contain a Sales Channel column.</div>';
  }

  // Top 10 Sub-Categories by Gross Profit
  const products = (data.product_performance || [])
   .slice()
   .sort((a, b) => Number(b.gross_profit || 0) - Number(a.gross_profit || 0))
   .slice(0, 10);

  renderFinancialChart('product-chart', {
   type: 'bar',
   data: {
    labels: products.map(x => x.segment),
    datasets: [{
     label: 'Gross Profit',
     data: products.map(x => Number(x.gross_profit || 0)),
     backgroundColor: products.map(x =>
      Number(x.gross_profit || 0) < 0 ? '#ef4444' : '#22c55e'
     ),
     borderRadius: 6
    }]
   },
   options: {
    indexAxis: 'y',
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
     legend: { display: false },
     tooltip: { callbacks: {
      label: c => 'Gross Profit: ' + money(c.raw)
     }}
    },
    scales: { x: { ticks: {
     callback: v => 'INR ' + (v / 1000000).toFixed(1) + 'M'
    }}}
   }
  });

  // Monthly Order Volume
  renderFinancialChart('orders-chart', {
   type: 'bar',
   data: {
    labels: trend.map(x => x.period),
    datasets: [{
     label: 'Orders',
     data: trend.map(x => Number(x.orders || 0)),
     backgroundColor: '#06b6d4',
     borderRadius: 5
    }]
   },
   options: {
    responsive: true,
    maintainAspectRatio: false,
    plugins: { legend: { position: 'bottom' } },
    scales: { y: { beginAtZero: true } }
   }
  });

  document.getElementById('category-table').innerHTML =
   '<table><thead><tr><th>Category</th><th>Revenue</th><th>Gross Profit</th><th>Margin</th><th>Refund Rate</th></tr></thead><tbody>' +
   categories.map(x => `<tr>
    <td>${safe(x.segment)}</td>
    <td>${money(x.revenue)}</td>
    <td>${money(x.gross_profit)}</td>
    <td>${Number(x.margin_pct).toFixed(2)}%</td>
    <td>${Number(x.refund_rate).toFixed(2)}%</td>
   </tr>`).join('') + '</tbody></table>';

  const risks = data.loss_investigation || [];
  document.getElementById('business-risks').innerHTML =
   risks.length ? risks.map(x => `<div class="mapitem" style="margin-bottom:12px">
    <b>${safe(x.title)}</b>
    <div>${safe(x.note || '')}</div>
    <p><strong>Impact:</strong> ${safe(x.impact_label || 'Not quantified')}</p>
    <p><strong>Evidence:</strong> ${safe((x.factors || []).join('; '))}</p>
    <p><strong>Recommended action:</strong> ${safe(x.action)}</p>
   </div>`).join('') : 'No significant risks identified by this analysis.';

 } catch (error) {
  document.getElementById('financial-cards').textContent =
   'Financial analytics error: ' + error.message;
 }
}

loadFinancialAnalytics();

loadDashboard();


// =========================================================
// SAARTHIAI - LOCAL AI ANALYST CHAT
// =========================================================

const aiChatHistory = [];

const aiChatBox = document.getElementById('ai-chat-messages');
const aiChatForm = document.getElementById('ai-chat-form');
const aiChatInput = document.getElementById('ai-chat-input');
const aiSendButton = document.getElementById('ai-send-button');
const aiChatStatus = document.getElementById('ai-chat-status');

function aiDecodeText(value) {
    let text = String(value ?? '');

    // Decode numeric and double-encoded numeric HTML entities.
    for (let i = 0; i < 4; i++) {
        const decoded = text.replace(/&(?:amp;)?#(x[0-9a-f]+|\d+);/gi, function(match, code) {
            const number = code.toLowerCase().startsWith('x')
                ? parseInt(code.slice(1), 16)
                : parseInt(code, 10);

            try {
                return Number.isFinite(number) && number >= 0 && number <= 0x10FFFF
                    ? String.fromCodePoint(number)
                    : match;
            } catch {
                return match;
            }
        });

        if (decoded === text) break;
        text = decoded;
    }

    return text.replace(/&nbsp;/gi, ' ');
}

function buildLocalInsightAnswer(data) {
    const NL = String.fromCharCode(10);
    const results = Array.isArray(data.tool_results) ? data.tool_results : [];
    const sections = [];

    function money(value) {
        return new Intl.NumberFormat('en-IN', {
            style: 'currency',
            currency: 'INR',
            maximumFractionDigits: 0
        }).format(Number(value || 0));
    }

    results.forEach(function(item) {
        const result = item.result || '';

        if (Array.isArray(result.rows) && result.rows.length) {
            const dimension = aiDecodeText(result.dimension || 'segment');

            const lines = result.rows.slice(0, 3).map(function(row, index) {
                return (index + 1) + '. ' +
                    aiDecodeText(row.segment || 'Unknown') +
                    ' ? Revenue: ' + money(row.revenue) +
                    ', Revenue share: ' + Number(row.share_pct || 0).toFixed(2) + '%' +
                    ', Net profit: ' + money(row.net_profit);
            });

            sections.push(
                'Top ' + dimension + ' performers by revenue:' + NL +
                lines.join(NL)
            );

            if (result.rows.length > 3) {
                sections.push(
                    'The analysis contains ' + result.rows.length +
                    ' segments. The complete ranking is available in verified results.'
                );
            }
        }

        let findings = [];

        if (Array.isArray(result.issues)) {
            findings = findings.concat(result.issues);
        }

        if (Array.isArray(result.recommendations)) {
            findings = findings.concat(result.recommendations);
        }

        if (findings.length) {
            const lines = findings.slice(0, 6).map(function(issue, index) {
                const title = aiDecodeText(
                    issue.title || issue.problem || issue.segment || ('Finding ' + (index + 1))
                );

                const impact = aiDecodeText(issue.impact_label || issue.impact || '');
                const factors = Array.isArray(issue.factors)
                    ? issue.factors.map(aiDecodeText).filter(Boolean)
                    : [];

                const action = aiDecodeText(issue.action || '');
                const evidence = issue.evidence || {};
                const extra = [];

                if (evidence.margin_pct !== undefined) {
                    extra.push('Margin: ' + evidence.margin_pct + '%');
                }

                if (evidence.orders !== undefined) {
                    extra.push('Orders: ' + evidence.orders);
                }

                return (index + 1) + '. ' + title +
                    (impact ? NL + 'Impact: ' + impact : '') +
                    (factors.length ? NL + 'Evidence: ' + factors.join('; ') : '') +
                    (extra.length ? NL + 'Metrics: ' + extra.join('; ') : '') +
                    (action ? NL + 'Recommended action: ' + action : '');
            });

            sections.push('Business findings:' + NL + lines.join(NL + NL));
        }
    });

    const rowCount = Number(data.filtered_rows || 0);
    const intro = rowCount
        ? 'I analyzed ' + rowCount.toLocaleString('en-IN') + ' records.'
        : 'Your business analysis is complete.';

    if (!sections.length) {
        const tools = (data.tools_used || []).join(', ');
        return intro + (tools
            ? NL + 'Analysis performed: ' + tools + '.'
            : NL + 'Review the verified analytical results below.');
    }

    return intro + NL + NL + sections.join(NL + NL) +
        NL + NL +
        'These findings are based on the current dataset and selected filters. ' +
        'Review the verified results before making business decisions.';
}

function aiAddMessage(role, message) {
    const wrapper = document.createElement('div');
    wrapper.style.cssText =
        'padding:13px;margin-bottom:12px;border:1px solid var(--line);' +
        'border-radius:10px;background:var(--card);max-width:95%;';

    const heading = document.createElement('strong');
    heading.textContent = role === 'user' ? 'You' : 'SaarthiAI';

    const content = document.createElement('p');
    content.textContent = message;
    content.style.cssText = 'margin:8px 0 0;white-space:pre-wrap;line-height:1.6;';

    wrapper.appendChild(heading);
    wrapper.appendChild(content);
    aiChatBox.appendChild(wrapper);

    aiChatBox.scrollTop = aiChatBox.scrollHeight;
    return wrapper;
}

async function sendAIQuestion(question) {
    question = String(question || '').trim();

    if (!question || aiSendButton.disabled) return;

    aiAddMessage('user', question);

    aiChatHistory.push({
        role: 'user',
        content: question
    });

    aiChatInput.value = '';
    aiSendButton.disabled = true;
    aiSendButton.textContent = 'Analyzing...';
    aiChatStatus.textContent = 'SaarthiAI is analyzing your business data...';

    const loading = aiAddMessage('assistant', 'Analyzing data using local Python agents...');

    try {
        const filters = {
            start: document.getElementById('filter-start')?.value || null,
            end: document.getElementById('filter-end')?.value || null,
            region: document.getElementById('filter-region')?.value || null,
            category: document.getElementById('filter-category')?.value || null
        };

        const response = await fetch('/api/ai/ask', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                question: question,
                filters: filters,
                dataset_id: activeDatasetId || null,
                session_id: 'dashboard',
                history: aiChatHistory.slice(-6)
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                typeof data.detail === 'string'
                    ? data.detail
                    : 'AI Analyst request failed.'
            );
        }

        if (data.status !== 'success') {
            throw new Error(data.answer || 'Analysis could not be completed.');
        }

        loading.remove();

        const assistantAnswer = buildLocalInsightAnswer(data);

        aiAddMessage('assistant', assistantAnswer);

        aiChatHistory.push({
            role: 'assistant',
            content: assistantAnswer
        });


        if (data.tool_results && data.tool_results.length) {
            const resultsPanel = document.createElement('div');
            resultsPanel.style.cssText = 'margin:12px 0 16px;display:grid;gap:12px;';

            let recommendationCount = 0;

            data.tool_results.forEach(function(item) {
                const result = item.result || {};
                const recommendations = Array.isArray(result.recommendations)
                    ? result.recommendations
                    : Array.isArray(result.issues)
                        ? result.issues.map(function(issue) {
                            const evidence = issue.evidence || {};
                            const evidenceParts = [];

                            if (issue.impact_label) {
                                evidenceParts.push(issue.impact_label);
                            }

                            if (Array.isArray(issue.factors)) {
                                evidenceParts.push(...issue.factors);
                            }

                            if (evidence.margin_pct !== undefined) {
                                evidenceParts.push('Net margin: ' + evidence.margin_pct + '%');
                            }

                            if (evidence.orders !== undefined) {
                                evidenceParts.push('Orders: ' + evidence.orders);
                            }

                            return {
                                title: issue.title || issue.segment || 'Business finding',
                                problem: issue.title || '',
                                evidence: evidenceParts.join('; '),
                                impact: issue.impact_label || '',
                                action: issue.action || '',
                                priority: issue.priority || issue.severity || 'Medium',
                                limitations: issue.limitations || '',
                                context: issue.note || '',
                                confidence: issue.confidence || ''
                            };
                        })
                        : [];

                recommendations.forEach(function(rec) {
                    recommendationCount++;

                    const card = document.createElement('div');
                    card.style.cssText =
                        'padding:16px;border:1px solid var(--line);border-radius:12px;' +
                        'background:var(--card);display:grid;gap:9px;';

                    const header = document.createElement('div');
                    header.style.cssText =
                        'display:flex;justify-content:space-between;align-items:center;' +
                        'gap:10px;flex-wrap:wrap;';

                    const title = document.createElement('strong');
                    title.textContent = aiDecodeText(rec.title || 'Business recommendation');

                    const priority = document.createElement('span');
                    const level = String(rec.priority || 'Medium');
                    const critical = level.toLowerCase() === 'critical';
                    const high = level.toLowerCase() === 'high';

                    priority.textContent = level.charAt(0).toUpperCase() + level.slice(1).toLowerCase() + ' Priority';
                    priority.style.cssText =
                        'padding:5px 10px;border-radius:20px;font-size:11px;font-weight:700;' +
                        (critical
                            ? 'background:#fee2e2;color:#b91c1c;'
                            : high
                                ? 'background:#ffedd5;color:#c2410c;'
                                : 'background:#e0e7ff;color:#4338ca;');

                    header.appendChild(title);
                    header.appendChild(priority);
                    card.appendChild(header);

                    function addField(label, value) {
                        if (!value) return;

                        const block = document.createElement('div');
                        block.style.cssText = 'font-size:13px;line-height:1.55;';

                        const heading = document.createElement('strong');
                        heading.textContent = label + ': ';

                        const text = document.createElement('span');
                        text.textContent = aiDecodeText(value);

                        block.appendChild(heading);
                        block.appendChild(text);
                        card.appendChild(block);
                    }

                    addField('Problem', rec.problem);
                    addField('Evidence', rec.evidence);
                    addField('Potential impact', rec.impact);
                    addField('Recommended action', rec.action);
                    addField('Context', rec.context);
                    addField('Confidence', rec.confidence);

                    if (rec.limitations) {
                        const note = document.createElement('div');
                        note.textContent = 'Limitation: ' + rec.limitations;
                        note.style.cssText =
                            'font-size:11px;color:var(--muted);padding-top:7px;' +
                            'border-top:1px solid var(--line);';
                        card.appendChild(note);
                    }

                    resultsPanel.appendChild(card);
                });
            });

            if (recommendationCount === 0) {
                const details = document.createElement('details');
                details.style.cssText =
                    'padding:12px;border:1px solid var(--line);' +
                    'border-radius:9px;background:var(--card);';

                const summary = document.createElement('summary');
                summary.textContent = 'View verified analytical results';
                summary.style.cursor = 'pointer';

                const pre = document.createElement('pre');
                pre.textContent = JSON.stringify(data.tool_results, null, 2);
                pre.style.cssText =
                    'white-space:pre-wrap;overflow-wrap:anywhere;' +
                    'font-size:12px;max-height:300px;overflow:auto;margin-top:12px;';

                details.appendChild(summary);
                details.appendChild(pre);
                resultsPanel.appendChild(details);
            } else {
                const details = document.createElement('details');
                details.style.cssText =
                    'padding:12px;border:1px solid var(--line);' +
                    'border-radius:9px;background:var(--card);';

                const summary = document.createElement('summary');
                summary.textContent =
                    'View raw verified results (' + recommendationCount + ' recommendations)';
                summary.style.cursor = 'pointer';

                const pre = document.createElement('pre');
                pre.textContent = JSON.stringify(data.tool_results, null, 2);
                pre.style.cssText =
                    'white-space:pre-wrap;overflow-wrap:anywhere;' +
                    'font-size:12px;max-height:300px;overflow:auto;margin-top:12px;';

                details.appendChild(summary);
                details.appendChild(pre);
                resultsPanel.appendChild(details);
            }

            aiChatBox.appendChild(resultsPanel);
        }

        const tools = (data.tools_used || []).join(', ') || 'Local analysis';

        aiChatStatus.textContent =
            'Analysis complete | ' + tools +
            ' | Records analyzed: ' + (data.filtered_rows ?? 'N/A');

        aiChatBox.scrollTop = aiChatBox.scrollHeight;

    } catch (error) {
        loading.remove();
        aiAddMessage(
            'assistant',
            'Unable to complete the analysis: ' + error.message
        );
        aiChatStatus.textContent = 'Please try again.';
    } finally {
        aiSendButton.disabled = false;
        aiSendButton.textContent = 'Send';
        aiChatInput.focus();
    }
}

aiChatForm.addEventListener('submit', function(event) {
    event.preventDefault();
    sendAIQuestion(aiChatInput.value);
});

document.querySelectorAll('.ai-suggestion').forEach(function(button) {
    button.addEventListener('click', function() {
        sendAIQuestion(button.dataset.question);
    });
});

// Connect the existing AI Analyst sidebar navigation.
document.querySelectorAll('.nav').forEach(function(item) {
    if (item.textContent.includes('AI Analyst')) {
        item.style.cursor = 'pointer';
        item.addEventListener('click', function() {
            document.getElementById('ai-analyst-panel')
                .scrollIntoView({ behavior: 'smooth', block: 'start' });
        });
    }
});

// =========================================================
// SAARTHIAI ANALYSIS HISTORY + EXECUTION TRACE
// =========================================================

async function loadAnalysisHistory() {
    const status = document.getElementById('history-status');
    const list = document.getElementById('history-list');
    if (!status || !list) return;

    status.textContent = 'Loading analysis history...';
    list.replaceChildren();

    try {
        const response = await fetch('/api/history');
        const data = await response.json();
        if (!response.ok || data.status !== 'success') {
            throw new Error(data.detail || 'Unable to load history.');
        }

        const records = Array.isArray(data.history) ? data.history : [];
        if (!records.length) {
            status.textContent = 'No saved analyses yet. Ask a question in AI Analyst to create your first history record.';
            return;
        }

        status.textContent = records.length + ' saved analysis record(s).';

        records.forEach(function(record) {
            const card = document.createElement('article');
            card.style.cssText = 'padding:16px;border:1px solid var(--border,#334155);border-radius:12px;background:var(--card,#111827);';

            const question = document.createElement('h3');
            question.textContent = record.question || 'Untitled analysis';
            question.style.cssText = 'font-size:15px;margin:0 0 8px;';
            card.appendChild(question);

            const meta = document.createElement('p');
            const dateText = record.created_at
                ? new Date(record.created_at * 1000).toLocaleString()
                : 'Date unavailable';
            meta.textContent = dateText + ' | ' +
                (record.dataset_name || 'Dataset') + ' | ' +
                (record.filtered_rows ?? 'N/A') + ' rows | ' +
                (record.duration_ms ?? 'N/A') + ' ms | ' +
                (record.status || 'unknown');
            meta.style.cssText = 'font-size:12px;color:var(--muted,#94a3b8);margin:0 0 10px;';
            card.appendChild(meta);

            const answer = document.createElement('p');
            answer.textContent = record.answer || 'No answer stored.';
            answer.style.cssText = 'font-size:13px;line-height:1.6;white-space:pre-wrap;margin:0 0 12px;';
            card.appendChild(answer);

            const traceTitle = document.createElement('strong');
            traceTitle.textContent = 'Execution Trace';
            traceTitle.style.cssText = 'display:block;font-size:13px;margin-bottom:7px;';
            card.appendChild(traceTitle);

            const trace = Array.isArray(record.execution_trace) ? record.execution_trace : [];
            if (!trace.length) {
                const emptyTrace = document.createElement('p');
                emptyTrace.textContent = 'No tools were executed for this analysis.';
                emptyTrace.style.cssText = 'font-size:12px;color:var(--muted,#94a3b8);margin:0;';
                card.appendChild(emptyTrace);
            } else {
                trace.forEach(function(step, index) {
                    const line = document.createElement('div');
                    line.style.cssText = 'font-size:12px;padding:7px 9px;margin-top:5px;border-radius:7px;background:rgba(148,163,184,.08);';
                    line.textContent = (index + 1) + '. ' +
                        (step.agent || step.tool || 'Agent') + ' | ' +
                        (step.status || 'unknown') + ' | ' +
                        (step.duration_ms ?? 'N/A') + ' ms';
                    card.appendChild(line);
                });
            }

            list.appendChild(card);
        });
    } catch (error) {
        status.textContent = 'History error: ' + error.message;
    }
}

const historyNav = document.getElementById('history-nav');
if (historyNav) {
    historyNav.style.cursor = 'pointer';
    historyNav.addEventListener('click', function() {
        document.getElementById('history-panel')
            .scrollIntoView({ behavior: 'smooth', block: 'start' });
        loadAnalysisHistory();
    });
    historyNav.addEventListener('keydown', function(event) {
        if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            historyNav.click();
        }
    });
}

const historyRefresh = document.getElementById('history-refresh');
if (historyRefresh) {
    historyRefresh.addEventListener('click', loadAnalysisHistory);
}

// =========================================================
// END SAARTHIAI AI ANALYST CHAT
// =========================================================

</script>
</body>
</html>
"""








