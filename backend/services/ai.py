"""AI Analyst: LLM plans which allowlisted tools to call, Python computes, LLM explains only the verified results."""
import json
import math
import os
import re

try:
    from emergentintegrations.llm.chat import LlmChat, UserMessage
except ImportError:
    LlmChat = None
    UserMessage = None

from lib.db import db
from services.agents import TOOLS

MODEL = ("anthropic", "claude-sonnet-5-5")

PLANNER_PROMPT = """You are the orchestrator of SaarthiAI, a business data analyst. You never compute numbers yourself.
Choose up to 5 tools from this allowlist to answer the user's question:
{tools}
Dataset columns available (role -> source column): {mapping}
Available capabilities: {avail}
Return ONLY compact JSON: {{"intent": "<short intent>", "tools": [{{"name": "...", "args": {{...}}}}], "search_documents": true|false, "doc_query": "<keywords or empty>", "unanswerable": null | "<what data is missing>"}}
Set search_documents true when the question mentions policy, strategy, guideline, document, contract or company rules."""

EXPLAIN_PROMPT = """You are SaarthiAI's AI Data Analyst. Explain results to a non-technical business owner.
STRICT RULES:
- Use ONLY numbers present in the TOOL RESULTS JSON. Never invent, estimate or recompute figures. Round sensibly; currency is {currency}.
- If a tool returned an error or data is missing, say exactly what is missing.
- Use cautious causal language ("associated with", "potential contributor", "requires investigation").
- Keep document-based claims separate under a "From your documents" heading and cite as [Doc: <name>, p.<page>].
Format in concise markdown with these sections: **Answer** (1-2 sentences), **Key numbers** (bullets), **Explanation**, **Limitations**, **Recommended next step**."""


def _chat(session: str, system: str):
    if LlmChat is None or UserMessage is None:
        raise RuntimeError("Optional LLM integration is not installed.")
    return LlmChat(api_key=os.environ["EMERGENT_LLM_KEY"], session_id=session, system_message=system).with_model(*MODEL).with_params(max_tokens=1400, temperature=0.2)


KEYWORD_ROUTES = [
    (r"forecast|predict|next \w+ months?|future", [("forecast", {"metric": "revenue", "horizon": 3})]),
    (r"anomal|unusual|outlier|spike|fraud", [("detect_anomalies", {})]),
    (r"recommend|action|suggest|what should", [("recommendations", {})]),
    (r"loss|losing|negative|risk", [("loss_investigation", {})]),
    (r"why .*(decrease|drop|declin|fall|increase|grow)", [("period_drivers", {"dimension": "category"}), ("period_drivers", {"dimension": "product"})]),
    (r"trend|monthly|over time|weekly", [("revenue_trend", {"freq": "month"})]),
    (r"quality|missing|duplicate", [("data_quality", {})]),
    (r"region", [("segment_breakdown", {"dimension": "region", "sort": "revenue"})]),
    (r"categor", [("segment_breakdown", {"dimension": "category", "sort": "revenue"})]),
    (r"product|sku|item", [("segment_breakdown", {"dimension": "product", "sort": "revenue"})]),
]


def fallback_plan(q: str) -> dict:
    ql = q.lower()
    selected = []

    # Broad business-performance questions need KPI analysis.
    if re.search(r"business performance|overall performance|analyze business|analyse business", ql):
        selected.append({"name": "get_kpis", "args": {}})

    # Collect every matching route instead of returning after the first.
    for pat, tools in KEYWORD_ROUTES:
        if re.search(pat, ql):
            for name, args in tools:
                item = {"name": name, "args": dict(args)}

                if name == "segment_breakdown":
                    if "profit" in ql:
                        item["args"]["sort"] = "net_profit"
                    if "expense" in ql or "cost" in ql:
                        item["args"]["sort"] = "expense" if "expense" in ql else "cost"
                    if re.search(r"poor|worst|lowest|least|weak", ql):
                        item["args"]["order"] = "asc"

                if not any(existing["name"] == name for existing in selected):
                    selected.append(item)

    selected = selected[:5]

    if selected:
        return {
            "intent": "multi-tool-keyword-routed",
            "tools": selected,
            "search_documents": bool(re.search(r"polic|strategy|guideline|document", ql)),
            "doc_query": q
        }

    return {
        "intent": "overview",
        "tools": [{"name": "get_kpis", "args": {}}],
        "search_documents": False,
        "doc_query": ""
    }


async def plan(question: str, mapping: dict, avail: dict, session: str) -> tuple[dict, str]:
    tools = "\n".join(f"- {k}: {v[1]}" for k, v in TOOLS.items())
    prompt = PLANNER_PROMPT.format(tools=tools, mapping=json.dumps(mapping), avail=json.dumps(avail))
    try:
        raw = await _chat(session + "-plan", prompt).send_message(UserMessage(text=question))
        m = re.search(r"\{.*\}", raw, re.S)
        p = json.loads(m.group(0)) if m else None
        if p and isinstance(p.get("tools"), list):
            p["tools"] = [t for t in p["tools"] if isinstance(t, dict) and t.get("name") in TOOLS][:5]
            if p["tools"] or p.get("unanswerable") or p.get("search_documents"):
                return p, "llm"
    except Exception:  # noqa: BLE001
        pass
    return fallback_plan(question), "keyword-fallback"


async def explain_stream(question: str, results: list[dict], docs: list[dict], currency: str, history: list[dict], session: str):
    payload = json.dumps(
        {"question": question, "tool_results": results, "document_passages": docs},
        default=str
    )[:60000]

    hist = "\\n".join(
        f"{m['role'].upper()}: {m['content'][:400]}"
        for m in history[-4:]
    )

    prompt = (
        (f"Recent conversation:\\n{hist}\\n\\n" if hist else "")
        + f"TOOL RESULTS JSON:\\n{payload}\\n\\nUser question: {question}"
    )

    try:
        chat = _chat(session, EXPLAIN_PROMPT.format(currency=currency))
        answer = await chat.send_message(UserMessage(text=prompt))

        if answer:
            yield answer
            return

    except Exception:
        pass

    tool_names = [
        str(item.get("tool", item.get("name", "Analysis tool")))
        for item in results
        if isinstance(item, dict)
    ]

    summary = (
        "SaarthiAI completed the analysis using its local Python analytical agents. "
        "The external AI explanation service is unavailable in Free Mode. "
    )

    if tool_names:
        summary += "Analysis performed: " + ", ".join(tool_names) + ". "

    summary += (
        "The verified calculations are included in the tool_results section "
        "of this API response."
    )

    yield summary

TOKEN = re.compile(r"[a-z0-9]{3,}")
STOP = {"the", "and", "for", "with", "that", "this", "are", "our", "what", "which", "does", "from", "have", "how", "why", "whether", "company", "product"}


async def search_documents(user_id: str, workspace_id: str, query: str, k: int = 4) -> list[dict]:
    """Keyword retrieval (BM25-style TF-IDF) over the workspace's knowledge-document chunks."""
    terms = [t for t in TOKEN.findall(query.lower()) if t not in STOP]
    if not terms:
        return []
    chunks = await db.doc_chunks.find({"user_id": user_id, "workspace_id": workspace_id}, {"_id": 0}).to_list(5000)
    if not chunks:
        return []
    n = len(chunks)
    toks = [TOKEN.findall(c["text"].lower()) for c in chunks]
    df = {t: sum(1 for tk in toks if any(w.startswith(t[:6]) for w in tk)) for t in terms}
    scored = []
    for c, tk in zip(chunks, toks):
        s = 0.0
        for t in terms:
            tf = sum(1 for w in tk if w.startswith(t[:6]))
            if tf:
                s += math.log(1 + n / (df[t] or 1)) * (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * len(tk) / 150))
        if s > 0:
            scored.append((s, c))
    scored.sort(key=lambda x: -x[0])
    return [{"document": c["document_name"], "page": c["page"], "text": c["text"][:900], "score": round(s, 2)} for s, c in scored[:k]]
