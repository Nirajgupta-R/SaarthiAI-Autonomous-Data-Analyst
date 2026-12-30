"""Synthetic retail/e-commerce demo dataset (clearly labelled). Deterministic seed; includes realistic issues to investigate."""
import numpy as np
import pandas as pd

PRODUCTS = [
    ("Wireless Earbuds Pro", "Electronics", 2499, 0.55), ("Smart Watch X2", "Electronics", 5999, 0.62),
    ("Bluetooth Speaker Mini", "Electronics", 1799, 0.58), ("Ergo Office Chair", "Furniture", 8999, 0.70),
    ("Standing Desk Lite", "Furniture", 14999, 1.08), ("Bookshelf Oak", "Furniture", 4599, 0.66),
    ("Cotton Kurta Set", "Apparel", 1299, 0.45), ("Running Shoes Air", "Apparel", 3499, 0.52),
    ("Denim Jacket Classic", "Apparel", 2799, 0.50), ("Organic Green Tea", "Grocery", 349, 0.60),
    ("Cold-Pressed Oil 1L", "Grocery", 499, 0.72), ("Basmati Rice 5kg", "Grocery", 899, 0.80),
    ("Face Serum Vit-C", "Beauty", 899, 0.35), ("Herbal Shampoo", "Beauty", 449, 0.40), ("Yoga Mat Premium", "Sports", 1499, 0.55),
]
REGIONS = {"North": 1.2, "West": 1.35, "South": 1.1, "East": 0.75, "Central": 0.6}
CHANNELS = {"Website": 0.5, "Mobile App": 0.35, "Marketplace": 0.15}
PAYMENTS = {"UPI": 0.45, "Card": 0.3, "COD": 0.15, "Net Banking": 0.1}


def generate(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    rows, oid = [], 100000
    customers = [f"CUST-{i:05d}" for i in range(1, 2201)]
    for d in days:
        season = 1 + 0.25 * np.sin(2 * np.pi * (d.dayofyear - 250) / 365) + (0.45 if d.month in (10, 11) else 0)
        trend = 1 + (d - days[0]).days / 730 * 0.35
        n = rng.poisson(14 * season * trend)
        if d == pd.Timestamp("2025-03-14"):
            n *= 5  # flash-sale spike → anomaly
        if pd.Timestamp("2025-07-08") <= d <= pd.Timestamp("2025-07-10"):
            n = max(1, n // 6)  # outage → anomaly
        for _ in range(n):
            oid += 1
            pi = rng.choice(len(PRODUCTS), p=np.array([9, 6, 8, 4, 3, 4, 10, 7, 6, 9, 8, 7, 8, 7, 4]) / 100)
            name, cat, price, cost_ratio = PRODUCTS[pi]
            region = rng.choice(list(REGIONS), p=np.array(list(REGIONS.values())) / sum(REGIONS.values()))
            qty = int(rng.choice([1, 1, 1, 2, 2, 3])) if price < 3000 else 1
            disc_rate = float(rng.choice([0, 0, 0.05, 0.1, 0.15])) + (0.12 if cat == "Furniture" and d.year == 2025 else 0)
            gross = price * qty
            discount = round(gross * disc_rate, 2)
            revenue = round(gross - discount, 2)
            cr = cost_ratio * (1.12 if cat == "Apparel" and d >= pd.Timestamp("2025-07-01") else 1)
            cost = round(price * qty * cr * rng.uniform(0.95, 1.05), 2)
            ship = round(rng.uniform(40, 120) * (2.2 if region == "East" else 1) + (250 if cat == "Furniture" else 0), 2)
            mkt = round(revenue * rng.uniform(0.03, 0.07), 2)
            ret_p = 0.32 if name == "Smart Watch X2" else (0.08 if cat == "Apparel" else 0.03)
            rows.append({"Order Date": d.strftime("%Y-%m-%d"), "Order ID": f"ORD-{oid}", "Customer ID": rng.choice(customers),
                         "Product": name, "Category": cat, "Region": region,
                         "Sales Channel": rng.choice(list(CHANNELS), p=list(CHANNELS.values())),
                         "Payment Method": rng.choice(list(PAYMENTS), p=list(PAYMENTS.values())),
                         "Quantity": qty, "Unit Price": price, "Discount": discount, "Revenue": revenue, "COGS": cost,
                         "Operating Expense": round(ship + mkt, 2), "Returned": "Yes" if rng.random() < ret_p else "No"})
    df = pd.DataFrame(rows)
    # a few realistic data-quality defects
    idx = rng.choice(len(df), 40, replace=False)
    df.loc[idx[:20], "Region"] = None
    df.loc[idx[20:30], "Customer ID"] = None
    df = pd.concat([df, df.sample(25, random_state=1)], ignore_index=True)
    return df
