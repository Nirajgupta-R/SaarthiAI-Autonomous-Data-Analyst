"""Forecasting (chronological holdout model selection) and anomaly detection (robust z-score + Isolation Forest)."""
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def _series(f: pd.DataFrame, metric: str, freq: str) -> pd.Series:
    v = f[~f["refunded"]] if metric != "expense" else f
    if metric == "orders":
        s = v.set_index("date")["order_id" if "order_id" in v else "_row"].resample(freq).nunique()
    else:
        s = v.set_index("date")[metric].resample(freq).sum()
    return s.astype(float)


def _fit_predict(name: str, train: pd.Series, h: int, season: int | None) -> np.ndarray:
    if name == "Moving Average (3)":
        return np.repeat(train.tail(3).mean(), h)
    if name == "Holt-Winters Exponential Smoothing":
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        use_season = season and len(train) >= 2 * season + 2
        m = ExponentialSmoothing(train.values, trend="add", damped_trend=True,
                                 seasonal="add" if use_season else None, seasonal_periods=season if use_season else None,
                                 initialization_method="estimated").fit()
        return m.forecast(h)
    if name == "Linear Regression (trend + seasonality)":
        from sklearn.linear_model import Ridge
        n = len(train)
        def feats(idx):
            X = np.c_[idx]
            if season:
                X = np.c_[X, np.sin(2 * np.pi * idx / season), np.cos(2 * np.pi * idx / season)]
            return X
        m = Ridge(alpha=1.0).fit(feats(np.arange(n)), train.values)
        return m.predict(feats(np.arange(n, n + h)))
    raise ValueError(name)


MODELS = ["Moving Average (3)", "Holt-Winters Exponential Smoothing", "Linear Regression (trend + seasonality)"]


def forecast(f: pd.DataFrame, metric: str = "revenue", horizon: int = 3, freq: str = "auto") -> dict:
    if "date" not in f or metric not in f.columns and metric != "orders":
        return {"ok": False, "reason": f"Forecasting needs a date column and a '{metric}' column."}
    span = (f["date"].max() - f["date"].min()).days if len(f) else 0
    if freq == "auto":
        freq = "week" if span < 400 else "month"
    rule, season = ("W-MON", 52) if freq == "week" else ("MS", 12)
    s = _series(f, metric, rule)
    s = s.iloc[1:-1] if len(s) > 4 else s  # drop partial first/last periods
    min_n = 16 if freq == "week" else 12
    if len(s) < min_n:
        return {"ok": False, "reason": f"Only {len(s)} {freq}ly periods available; at least {min_n} are needed for a reliable forecast.", "periods": len(s)}
    if (s == 0).mean() > 0.3:
        return {"ok": False, "reason": "More than 30% of periods are zero — the series is too sparse to forecast reliably."}
    test_n = max(3, int(round(len(s) * 0.2)))
    train, test = s.iloc[:-test_n], s.iloc[-test_n:]
    scores = []
    for name in MODELS:
        try:
            pred = _fit_predict(name, train, test_n, season)
            err = test.values - pred
            mae, rmse = float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err ** 2)))
            mape = float(np.mean(np.abs(err / test.values)) * 100) if (test.values > 0).all() else None
            scores.append({"model": name, "mae": round(mae, 2), "rmse": round(rmse, 2), "mape": round(mape, 2) if mape is not None else None})
        except Exception as e:  # noqa: BLE001
            scores.append({"model": name, "error": str(e)[:120]})
    ok = [x for x in scores if "mae" in x]
    if not ok:
        return {"ok": False, "reason": "All candidate models failed to fit.", "candidates": scores}
    best = min(ok, key=lambda x: x["mae"])
    pred_test = _fit_predict(best["model"], train, test_n, season)
    resid_sd = float(np.std(test.values - pred_test, ddof=1)) if test_n > 1 else best["rmse"]
    fc = _fit_predict(best["model"], s, horizon, season)
    step = pd.tseries.frequencies.to_offset(rule)
    future = [s.index[-1] + step * (i + 1) for i in range(horizon)]
    hist = [{"period": i.strftime("%Y-%m-%d"), "actual": round(float(v), 2), "type": "history"} for i, v in s.items()]
    for i, v in zip(test.index, pred_test):
        for h in hist:
            if h["period"] == i.strftime("%Y-%m-%d"):
                h["validation_pred"] = round(float(v), 2)
    fut = []
    for k, (d, v) in enumerate(zip(future, fc), start=1):
        w = 1.96 * resid_sd * np.sqrt(k)
        fut.append({"period": d.strftime("%Y-%m-%d"), "forecast": round(float(v), 2), "lower": round(float(max(v - w, 0)), 2), "upper": round(float(v + w), 2), "type": "forecast"})
    rel = best["mae"] / max(float(s.tail(test_n).mean()), 1e-9) * 100
    limitations = ["Prediction interval assumes validation residuals are roughly normal and stable.",
                   "Does not account for promotions, pricing changes or external events not present in the data.",
                   "First and last periods were dropped as potentially partial."]
    if best["mape"] is None:
        limitations.append("MAPE omitted: validation period contains zero values.")
    return {"ok": True, "metric": metric, "frequency": freq, "horizon": horizon, "model": best["model"], "metrics": best,
            "candidates": scores, "validation": {"train_periods": len(train), "test_periods": test_n,
                                                 "test_start": test.index[0].strftime("%Y-%m-%d"), "test_end": test.index[-1].strftime("%Y-%m-%d"),
                                                 "method": "chronological holdout (last 20% of periods)"},
            "relative_error_pct": round(rel, 1), "confidence": "high" if rel < 10 else ("medium" if rel < 25 else "low"),
            "history": hist, "forecast": fut, "limitations": limitations}


def anomalies(f: pd.DataFrame, avail: dict) -> dict:
    out, series = [], []
    if "date" in f and avail["revenue"]:
        v = f[~f["refunded"]]
        daily = v.set_index("date")["revenue"].resample("D").sum()
        daily = daily[daily.index.dayofweek >= 0]
        if len(daily) >= 21:
            base = daily.rolling(15, center=True, min_periods=7).median()
            mad = (daily - base).abs().rolling(29, center=True, min_periods=10).median().replace(0, np.nan)
            z = 0.6745 * (daily - base) / mad
            for d, val in daily.items():
                zz = z.get(d)
                series.append({"date": d.strftime("%Y-%m-%d"), "value": round(float(val), 2), "baseline": round(float(base.get(d)), 2) if pd.notna(base.get(d)) else None,
                               "anomaly": bool(pd.notna(zz) and abs(zz) > 4)})
                if pd.notna(zz) and abs(zz) > 4:
                    b = float(base[d])
                    out.append({"id": f"rev-{d:%Y%m%d}", "kind": "Revenue spike" if zz > 0 else "Revenue drop", "metric": "daily revenue", "date": d.strftime("%Y-%m-%d"),
                                "observed": round(float(val), 2), "expected": round(b, 2), "deviation_pct": round((val - b) / b * 100, 1) if b else None,
                                "score": round(float(abs(zz)), 1), "severity": "critical" if abs(zz) > 8 else "warning", "method": "Robust z-score vs 15-day rolling median (MAD)",
                                "explanation": f"Daily revenue was {abs(zz):.1f} robust standard deviations {'above' if zz > 0 else 'below'} the local baseline.",
                                "records": {"date": d.strftime("%Y-%m-%d")}})
        if "expense" in f:
            mexp = f.set_index("date")["expense"].resample("MS").sum()
            if len(mexp) >= 6:
                med, mad2 = mexp.median(), (mexp - mexp.median()).abs().median() or np.nan
                for d, val in mexp.items():
                    zz = 0.6745 * (val - med) / mad2 if pd.notna(mad2) else 0
                    if abs(zz) > 3.5:
                        out.append({"id": f"exp-{d:%Y%m}", "kind": "Unusual expense", "metric": "monthly operating expense", "date": d.strftime("%Y-%m"),
                                    "observed": round(float(val), 2), "expected": round(float(med), 2), "deviation_pct": round((val - med) / med * 100, 1) if med else None,
                                    "score": round(float(abs(zz)), 1), "severity": "warning", "method": "Robust z-score vs median month",
                                    "explanation": "Monthly operating expenses deviate strongly from the typical month.", "records": {"month": d.strftime("%Y-%m")}})
    feats = [c for c in ("revenue", "quantity", "discount", "unit_price") if c in f]
    if avail["revenue"] and len(f) >= 200 and feats:
        from sklearn.ensemble import IsolationForest
        X = f[feats].fillna(0)
        iso = IsolationForest(n_estimators=150, contamination=0.005, random_state=42).fit(X)
        sc = -iso.score_samples(X)
        flagged = f.assign(_score=sc)[iso.predict(X) == -1].sort_values("_score", ascending=False).head(15)
        med = f[feats].median()
        for _, r in flagged.iterrows():
            drivers = sorted(feats, key=lambda c: -abs((r[c] or 0) - med[c]) / (f[c].std() or 1))[:2]
            out.append({"id": f"txn-{int(r['_row'])}", "kind": "Unusual transaction", "metric": "transaction profile", "date": r["date"].strftime("%Y-%m-%d") if "date" in r and pd.notna(r["date"]) else None,
                        "observed": round(float(r["revenue"] or 0), 2), "expected": round(float(med["revenue"]), 2), "deviation_pct": round((r["revenue"] - med["revenue"]) / med["revenue"] * 100, 1) if med["revenue"] else None,
                        "score": round(float(r["_score"]), 3), "severity": "warning", "method": "Isolation Forest (multivariate)",
                        "explanation": "Unusual combination of " + ", ".join(f"{c}={r[c]:.2f} (median {med[c]:.2f})" for c in drivers) + ".", "records": {"row": int(r["_row"])}})
    if avail["refund"] and "product" in f:
        rr = f.groupby("product")["refunded"].agg(["mean", "size"])
        rr = rr[rr["size"] >= 20]
        if len(rr) >= 5:
            med, mad3 = rr["mean"].median(), (rr["mean"] - rr["mean"].median()).abs().median() or 0.01
            for p, r in rr.iterrows():
                zz = 0.6745 * (r["mean"] - med) / mad3
                if zz > 3.5 and r["mean"] > med * 1.5:
                    out.append({"id": f"ref-{p}", "kind": "Abnormal refund rate", "metric": "refund rate", "date": None, "segment": str(p),
                                "observed": round(float(r["mean"] * 100), 1), "expected": round(float(med * 100), 1), "deviation_pct": round((r["mean"] - med) / med * 100, 1) if med else None,
                                "score": round(float(zz), 1), "severity": "critical" if r["mean"] > 3 * med else "warning", "method": "Robust z-score across products",
                                "explanation": f"{p} has a {r['mean'] * 100:.1f}% refund rate vs a median of {med * 100:.1f}% across products ({int(r['size'])} orders).",
                                "records": {"product": str(p), "refunded": True}})
    sev = {"critical": 0, "warning": 1}
    out.sort(key=lambda a: (sev.get(a["severity"], 2), -a["score"]))
    return {"anomalies": out, "series": series,
            "disclaimer": "Anomalies are statistically unusual observations, not confirmed business problems or fraud. Inspect the source records before acting."}
