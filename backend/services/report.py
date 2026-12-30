"""Report Generation Agent: professional PDF reports (ReportLab + matplotlib) from real computed analytics."""
import io
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import Image, PageBreak, Paragraph as _ReportLabParagraph, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402

from services import analytics as A  # noqa: E402
from services import insights as I  # noqa: E402
from services import ml  # noqa: E402

NAVY = colors.HexColor("#0B132B")
BLUE = colors.HexColor("#2563EB")
TYPES = {
    "executive": "Executive Business Report", "revenue_profit": "Revenue & Profit Report", "data_quality": "Data Quality Report",
    "forecasting": "Forecasting Report", "anomaly": "Anomaly Report", "complete": "Complete Business Intelligence Report",
}
SECTIONS = {
    "executive": ["summary", "kpis", "findings", "recs"],
    "revenue_profit": ["kpis", "revenue", "profit", "findings"],
    "data_quality": ["dataset", "quality"],
    "forecasting": ["forecast"],
    "anomaly": ["anomalies"],
    "complete": ["summary", "dataset", "quality", "kpis", "revenue", "profit", "findings", "anomalies", "forecast", "recs"],
}

ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=ss["Heading1"], textColor=NAVY, fontSize=17, spaceAfter=8)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=BLUE, fontSize=12.5, spaceBefore=8)
BODY = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13.5)
SMALL = ParagraphStyle("s", parent=BODY, fontSize=8, textColor=colors.HexColor("#64748B"))

def Paragraph(text, style=None, *args, **kwargs):
    """Normalize punctuation unsupported by the built-in PDF font."""
    if isinstance(text, str):
        replacements = {
            "\u2014": "-",   # em dash
            "\u2013": "-",   # en dash
            "\u2212": "-",   # mathematical minus
            "\u2011": "-",   # non-breaking hyphen
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
    return _ReportLabParagraph(text, style, *args, **kwargs)




def _fmt(v, unit="money", cur="INR"):
    if v is None:
        return "Unavailable"
    if unit == "pct":
        return f"{v:.1f}%"
    if unit == "count":
        return f"{v:,.0f}"
    return f"{cur} {v:,.0f}"


def _table(rows, widths=None):
    def clean_cell(value):
        if isinstance(value, str):
            for char in (chr(0x2014), chr(0x2013), chr(0x2212), chr(0x2011)):
                value = value.replace(char, "-")
        return value

    rows = [[clean_cell(cell) for cell in row] for row in rows]

    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#E2E8F0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F8FAFC")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return t

def _chart(fn, w=16, h=6.2):
    fig, ax = plt.subplots(figsize=(8, 3.1), dpi=130)
    fn(ax)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return Image(buf, width=w * cm, height=h * cm)


def build(rtype: str, ds: dict, f, avail: dict, meta: dict, filters: dict, user_label: str) -> bytes:
    cur = ds.get("currency", "INR")
    k = A.kpis(f, avail, filters.get("start"), filters.get("end"))
    t = k["totals"]
    has_order_id = "order_id" in f.columns
    profit_from_source = (
        bool(avail.get("profit_col")) and not bool(avail.get("cost"))
    )

    def report_wording(value):
        value = str(value)
        if profit_from_source:
            value = value.replace("gross profit", "mapped Profit")
            value = value.replace("Gross Profit", "Mapped Profit")
            value = value.replace("gross margin", "mapped Profit margin")
        if not has_order_id:
            value = value.replace(" orders", " records")
        return value

    story = []
    now = datetime.now(timezone.utc).strftime("%d %b %Y, %H:%M UTC")
    period = f"{filters.get('start') or (f['date'].min().date() if 'date' in f and len(f) else 'all')} → {filters.get('end') or (f['date'].max().date() if 'date' in f and len(f) else 'all')}"
    story += [Spacer(1, 5 * cm), Paragraph("SaarthiAI", ParagraphStyle("brand", fontSize=13, textColor=BLUE)), Spacer(1, 6),
              Paragraph(TYPES[rtype], ParagraphStyle("t", fontSize=26, leading=30, textColor=NAVY)), Spacer(1, 14),
              Paragraph(f"Dataset: <b>{ds['name']}</b>{' (SYNTHETIC DEMO DATA)' if ds.get('is_demo') else ''}", BODY),
              Paragraph(f"Period: {period} &nbsp;·&nbsp; Currency: {cur} &nbsp;·&nbsp; Rows analysed: {len(f):,}", BODY),
              Paragraph(f"Generated: {now} for {user_label}", BODY), Spacer(1, 30),
              Paragraph("From Raw Data to Intelligent Decisions. All figures are computed directly from the dataset by deterministic Python analytics; no values are estimated by an AI model.", SMALL), PageBreak()]
    secs = SECTIONS[rtype]
    if "summary" in secs:
        s = I.executive_summary(f, avail, cur, k)

        headline = report_wording(s["headline"])

        story += [
            Paragraph("Executive Summary", H1),
            Paragraph(headline, BODY),
            Spacer(1, 4),
        ]

        status_label = (
            "Profitability status (based on mapped source Profit)"
            if profit_from_source else "Profitability status"
        )

        bullets = [
            f"{status_label}: <b>{s['profitability']}</b>"
        ]

        for d in ("category", "product"):
            if s.get(f"best_{d}"):
                best = s[f"best_{d}"]
                worst = s[f"worst_{d}"]

                metric = best["metric"].replace("_", " ")
                if profit_from_source and metric == "gross profit":
                    metric = "mapped Profit"

                bullets.append(
                    f"Best {d}: <b>{best['name']}</b> "
                    f"({metric} {_fmt(best['value'], 'money', cur)}); "
                    f"{'lowest-profit' if d == 'category' else 'lowest-performing'}: <b>{worst['name']}</b> "
                    f"({_fmt(worst['value'], 'money', cur)})"
                )

        bullets += [report_wording(f"Risk: {r}") for r in s["risks"]]
        bullets += [report_wording(f"Action: {a}") for a in s["actions"]]

        if profit_from_source:
            bullets.append(
                "Profit figures use the mapped source Profit column. "
                "COGS is not available in this dataset."
            )

        story += [Paragraph("&#8226; " + b, BODY) for b in bullets]

    if "dataset" in secs:
        p = ds["profile"]
        story += [Paragraph("Dataset Information", H1), Paragraph(f"Source file: {ds.get('source_file')} ({ds.get('source_type', '').upper()}{', sheet ' + ds['sheet'] if ds.get('sheet') else ''}). Cleaned analytical rows: {p['rows']:,}; columns: {p['columns']}. Version {ds.get('version', 1)}.", BODY),
                  _table([["Role", "Mapped column"]] + [[r, c] for r, c in (ds.get("mapping") or {}).items() if c], [6 * cm, 9 * cm])]
        story += [Paragraph(n, SMALL) for n in meta["notes"]]
    if "quality" in secs:
        q = ds["profile"]["quality"]
        story += [Paragraph("Data Quality Overview", H1), Paragraph(f"Quality score <b>{q['score']}/100</b>. {q['formula']}. This score is calculated on the cleaned analytical dataset after preprocessing; it does not represent the original uploaded file.", BODY),
                  _table([["Component", "Score", "Definition"]] + [[c, f"{v}%", q["definitions"][c]] for c, v in q["components"].items()], [3.5 * cm, 2 * cm, 10 * cm])]
        iss = ds["profile"]["issues"][:12]
        if iss:
            story += [Spacer(1, 6), _table([["Severity", "Column", "Issue", "Suggestion"]] + [[i["severity"], i["column"] or "-", i["message"], Paragraph(i["suggestion"], SMALL)] for i in iss], [2 * cm, 3.5 * cm, 4.5 * cm, 6 * cm])]
    if "kpis" in secs:
        kpi_rows = []

        for c in k["cards"]:
            label = c["label"]
            formula = c["formula"]

            if c["key"] == "orders" and not has_order_id:
                label = "Total Records"
                formula = (
                    "Count of valid dataset records; "
                    "no Order ID column is mapped."
                )

            elif c["key"] == "aov" and not has_order_id:
                label = "Average Revenue per Record"
                formula = "Total Revenue divided by valid record count."

            elif c["key"] == "gross_profit" and profit_from_source:
                label = "Profit (mapped source Profit)"
                formula = (
                    "Sum of mapped source Profit values; "
                    "COGS is unavailable."
                )

            elif c["key"] == "net_profit" and profit_from_source:
                formula = (
                    "Mapped source Profit minus Operating Expenses; "
                    "unavailable because Operating Expenses are not mapped."
                )

            elif c["key"] == "net_margin":
                label = "Net Profit Margin"

            value = (
                _fmt(c["value"], c["unit"], cur)
                if c["available"]
                else Paragraph(c["reason"], SMALL)
            )

            change = (
                f"{c['change_pct']:+.1f}"
                f"{' pts' if c['unit'] == 'pct' else '%'}"
                if c["change_pct"] is not None
                else "N/A"
            )

            kpi_rows.append([
                label,
                value,
                change,
                Paragraph(formula, SMALL),
            ])

        story += [
            Paragraph("Key Performance Indicators", H1),
            _table(
                [["Metric", "Value", "Change", "Calculation"]] + kpi_rows,
                [4 * cm, 4 * cm, 2.2 * cm, 6 * cm],
            ),
        ]

        margin_notes = []

        if t.get("gross_margin") is not None:
            margin_label = (
                "Mapped Profit Margin (source Profit / Revenue)"
                if profit_from_source else "Gross Profit Margin"
            )
            margin_notes.append(
                f"{margin_label}: {t['gross_margin']:.1f}%."
            )

        if t.get("net_margin") is not None:
            margin_notes.append(
                f"Net Profit Margin: {t['net_margin']:.1f}%."
            )
        else:
            margin_notes.append(
                "Net Profit Margin: Unavailable because operating "
                "expenses are not mapped."
            )

        if margin_notes:
            story.append(Paragraph(" ".join(margin_notes), SMALL))

        if profit_from_source:
            story.append(
                Paragraph(
                    "The reported Profit value is taken from the mapped "
                    "source Profit column. It is not independently "
                    "calculated as Revenue minus COGS.",
                    SMALL,
                )
            )

        if k["comparison_label"]:
            story.append(
                Paragraph(
                    f"Change compares {k['comparison_label']}.",
                    SMALL,
                )
            )

    if "revenue" in secs and avail["revenue"]:
        ts = A.timeseries(f, avail, "month")
        story += [Paragraph("Revenue Analysis", H1)]
        if ts:
            story.append(_chart(lambda ax: (ax.plot([x["period"][:7] for x in ts], [x["revenue"] for x in ts], color="#2563EB", marker="o", ms=3),
                                            ax.set_title(f"Monthly revenue ({cur})", fontsize=9), ax.tick_params(axis="x", rotation=60))))
        for dim in ("category", "region"):
            rows = A.breakdown(f, avail, dim, top=10)
            if rows:
                story += [Paragraph(f"Revenue by {dim}", H2), _table([[dim.title(), "Revenue", "Share", "Orders" if has_order_id else "Records"]] + [[r["segment"], _fmt(r["revenue"], cur=cur), f"{r['share_pct']:.1f}%", f"{r['orders']:,}"] for r in rows])]
    if "profit" in secs:
        story += [Paragraph("Profitability Analysis" if profit_from_source else "Cost and Profitability Analysis", H1)]
        if not avail["gross_profit"]:
            story.append(Paragraph("Profit calculation unavailable: cost or expense data is missing.", BODY))
        else:
            wf = A.waterfall(t)
            chart_labels = [
                "Mapped Profit" if profit_from_source and w["name"] == "Gross Profit"
                else w["name"] for w in wf
            ]
            chart_title = "Revenue and Mapped Profit" if profit_from_source else "Profit bridge"
            story.append(
                _chart(lambda ax: (
                    ax.bar(chart_labels, [w["value"] for w in wf],
                           color=["#2563EB" if w["type"] == "total" else "#EF4444" for w in wf]),
                    ax.set_title(f"{chart_title} ({cur})", fontsize=9),
                ))
            )
            pk = "net_profit" if avail["net_profit"] else "gross_profit"
            pk_label = (
                "Net Profit" if avail["net_profit"]
                else ("Mapped Profit" if profit_from_source else "Gross Profit")
            )
            rows = A.breakdown(f, avail, "product", top=0, sort=pk) if "product" in f else []
            if rows:
                sel = rows[:6] + [r for r in rows[-4:] if r not in rows[:6]]
                story += [Paragraph(f"Product profitability (top and bottom by {pk_label})", H2),
                          _table([["Product", "Revenue", pk_label, "Profit / Revenue Margin"]] + [[r["segment"], _fmt(r["revenue"], cur=cur), _fmt(r.get(pk), cur=cur), f"{r['margin_pct']:.1f}%" if r.get("margin_pct") is not None else "-"] for r in sel])]
    if "findings" in secs:
        li = I.loss_investigation(f, avail, cur)
        story += [Paragraph("Important Findings - Loss Investigation", H1)]

        for item in li[:10]:
            finding_text = (
                f"<b>{item['title']}</b> "
                f"({item['severity']}, confidence {item['confidence']}): "
                f"{item['impact_label']}. "
                f"Factors: {'; '.join(item['factors'])}. "
                f"Action: {item['action']}"
            )
            story.append(Paragraph(report_wording(finding_text), BODY))

        if not li:
            story.append(
                Paragraph(
                    "No loss-making products detected in the selected data.",
                    BODY,
                )
            )

    an = None
    if "anomalies" in secs:
        an = ml.anomalies(f, avail)
        story += [Paragraph("Anomaly Detection Results", H1), Paragraph(an["disclaimer"], SMALL)]
        if an["anomalies"]:
            story.append(_table([["Type", "Date/Segment", "Observed", "Expected", "Severity"]] + [[a["kind"], a.get("date") or a.get("segment") or "-", f"{a['observed']:,.0f}", f"{a['expected']:,.0f}", a["severity"]] for a in an["anomalies"][:15]]))
        else:
            story.append(Paragraph("No statistically significant anomalies were detected.", BODY))
    if "forecast" in secs:
        fc = ml.forecast(f, "revenue", 3)
        story += [Paragraph("Forecasting Results", H1)]
        if not fc["ok"]:
            story.append(Paragraph(f"Forecast not produced: {fc['reason']}", BODY))
        else:
            h, fu = fc["history"], fc["forecast"]
            def draw(ax):
                ax.plot([x["period"] for x in h], [x["actual"] for x in h], color="#2563EB", label="Actual")
                ax.plot([x["period"] for x in fu], [x["forecast"] for x in fu], color="#8B5CF6", ls="--", marker="o", ms=3, label="Forecast")
                ax.fill_between([x["period"] for x in fu], [x["lower"] for x in fu], [x["upper"] for x in fu], color="#8B5CF6", alpha=0.15, label="95% interval")
                ax.set_xticks(ax.get_xticks()[::max(1, len(h) // 8)])
                ax.legend(fontsize=7)
                ax.tick_params(axis="x", rotation=45)
            story += [_chart(draw), Paragraph(f"Model: <b>{fc['model']}</b> selected by lowest MAE on a {fc['validation']['method']} ({fc['validation']['test_start']} to {fc['validation']['test_end']}). MAE {fc['metrics']['mae']:,.0f}, RMSE {fc['metrics']['rmse']:,.0f}{', MAPE ' + str(fc['metrics']['mape']) + '%' if fc['metrics']['mape'] is not None else ''}. Confidence: {fc['confidence']}.", BODY),
                      _table([["Period", "Forecast", "Lower", "Upper"]] + [[x["period"], _fmt(x["forecast"], cur=cur), _fmt(x["lower"], cur=cur), _fmt(x["upper"], cur=cur)] for x in fu])]
    if "recs" in secs:
        recs = I.recommendations(
            f, avail, cur, (an or ml.anomalies(f, avail))["anomalies"]
        )
        story += [Paragraph("Business Recommendations", H1)]

        for r in recs[:10]:
            rec_text = (
                f"<b>[{r['priority']}] {r['title']}</b> - "
                f"{r['problem']}. Evidence: {r['evidence']}. "
                f"Action: {r['action']} Impact: {r['impact']}. "
                f"Confidence: {r['confidence']}. "
                f"Limitations: {r['limitations']}"
            )
            story.append(Paragraph(report_wording(rec_text), BODY))

        if not recs:
            story.append(
                Paragraph(
                    "No recommendations: insufficient evidence.",
                    BODY,
                )
            )

    if avail.get("cost"):
        profit_method = "Gross Profit = Revenue minus COGS. "
    elif profit_from_source:
        profit_method = (
            "Profit = sum of the mapped source Profit column. "
            "COGS is unavailable, so this value is not independently "
            "calculated as Revenue minus COGS. "
        )
    else:
        profit_method = (
            "Profit calculation is unavailable because COGS and a mapped "
            "Profit column are missing. "
        )

    if profit_from_source:
        margin_method = (
            "Profit Margin = mapped source Profit divided by Revenue. "
        )
    else:
        margin_method = (
            "Gross Profit Margin = Gross Profit divided by Revenue. "
        )

    if avail.get("net_profit"):
        net_method = (
            "Net Profit = Profit measure minus Operating Expenses. "
            "Net Profit Margin = Net Profit divided by Revenue. "
        )
    else:
        net_method = (
            "Net Profit and Net Profit Margin are unavailable because "
            "operating expenses are not mapped. "
        )

    methodology_text = (
        "Data is profiled and cleaned (duplicates removed, types coerced) "
        "into an analytical copy while the original upload is preserved. "
        "Revenue excludes rows flagged as returned/refunded. "
        + profit_method + margin_method + net_method
        + "Forecasts select among moving-average, Holt-Winters and "
        "regression models by chronological holdout error. "
        "Anomalies use robust z-scores (median/MAD) and Isolation Forest."
    )

    story += [
        Paragraph("Methodology", H1),
        Paragraph(methodology_text, BODY),
              Paragraph("Limitations", H1),
              Paragraph("Findings describe statistical associations, not proven causes. Metrics depend on the column mapping confirmed by the user. " + " ".join(meta["notes"]), BODY),
              Paragraph("Conclusion", H1), Paragraph(report_wording(I.executive_summary(f, avail, cur, k)["headline"]) + " Review the prioritised recommendations and validate them with operational context before acting.", BODY)]

    def deco(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(2 * cm, 1.2 * cm, f"SaarthiAI · {TYPES[rtype]} · {ds['name']}")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.restoreState()

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm,
                      title=TYPES[rtype], author="SaarthiAI").build(story, onFirstPage=deco, onLaterPages=deco)
    return buf.getvalue()
