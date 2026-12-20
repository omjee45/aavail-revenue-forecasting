import os
import re
import numpy as np
import pandas as pd
from datetime import datetime


def fetch_data(data_dir):
    if not os.path.isdir(data_dir):
        raise Exception(f"Specified data directory does not exist: {data_dir}")

    files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith(".json")]
    if not files:
        raise Exception(f"No JSON files found in directory: {data_dir}")

    correct_columns = ["country", "customer_id", "day", "invoice", "month", "price", "stream_id", "times_viewed", "year"]
    all_dfs = []
    for f in sorted(files):
        df = pd.read_json(f)
        cols = set(df.columns)
        rename_map = {}
        if "total_price" in cols:
            rename_map["total_price"] = "price"
        if "StreamID" in cols:
            rename_map["StreamID"] = "stream_id"
        if "TimesViewed" in cols:
            rename_map["TimesViewed"] = "times_viewed"
        if rename_map:
            df = df.rename(columns=rename_map)
        all_dfs.append(df[correct_columns])

    df_all = pd.concat(all_dfs, ignore_index=True)
    df_all["invoice"] = df_all["invoice"].astype(str).apply(lambda x: re.sub(r"\D+", "", x))
    df_all["invoice_date"] = pd.to_datetime(
        df_all[["year", "month", "day"]].astype(str).agg("-".join, axis=1),
        errors="coerce"
    )
    df_all = df_all.dropna(subset=["invoice_date"])
    df_all["country"] = df_all["country"].str.lower().str.replace(" ", "_")
    return df_all


def convert_to_ts(df_orig, country=None):
    df = df_orig.copy()
    if country and country != "all":
        df = df[df["country"] == country.lower().replace(" ", "_")]
    if df.empty:
        raise Exception(f"No data found for country: {country}")

    start_month = df["invoice_date"].min().replace(day=1)
    end_date = df["invoice_date"].max()
    days = pd.date_range(start=start_month, end=end_date, freq="D")

    purchases = df.groupby("invoice_date")["invoice"].nunique()
    unique_invoices = df.groupby("invoice_date")["invoice"].nunique()
    unique_streams = df.groupby("invoice_date")["stream_id"].nunique()
    total_views = df.groupby("invoice_date")["times_viewed"].sum()
    revenue = df.groupby("invoice_date")["price"].sum()

    ts_df = pd.DataFrame({
        "date": days,
        "purchases": purchases.reindex(days, fill_value=0).values,
        "unique_invoices": unique_invoices.reindex(days, fill_value=0).values,
        "unique_streams": unique_streams.reindex(days, fill_value=0).values,
        "total_views": total_views.reindex(days, fill_value=0).values,
        "revenue": revenue.reindex(days, fill_value=0).values,
    })
    ts_df["year_month"] = ts_df["date"].dt.strftime("%Y-%m")
    return ts_df


def engineer_features(ts_df, training=True):
    dates = ts_df["date"].values
    eng_features = {"previous_7": [], "previous_14": [], "previous_28": [], "previous_70": [],
                    "previous_year": [], "recent_invoices": [], "recent_views": []}
    y = []
    n = len(ts_df)
    revenues = ts_df["revenue"].values
    invoices = ts_df["unique_invoices"].values
    views = ts_df["total_views"].values

    for d_idx in range(n):
        eng_features["previous_7"].append(revenues[max(0, d_idx - 7):d_idx].sum())
        eng_features["previous_14"].append(revenues[max(0, d_idx - 14):d_idx].sum())
        eng_features["previous_28"].append(revenues[max(0, d_idx - 28):d_idx].sum())
        eng_features["previous_70"].append(revenues[max(0, d_idx - 70):d_idx].sum())
        y_idx = d_idx - 365
        eng_features["previous_year"].append(revenues[max(0, y_idx - 30):max(0, y_idx)].sum() if y_idx > 0 else 0.0)
        eng_features["recent_invoices"].append(invoices[max(0, d_idx - 30):d_idx].mean() if d_idx > 0 else 0.0)
        eng_features["recent_views"].append(views[max(0, d_idx - 30):d_idx].mean() if d_idx > 0 else 0.0)
        y.append(revenues[d_idx:min(n, d_idx + 30)].sum())

    X = pd.DataFrame(eng_features)
    y = np.array(y)

    if training:
        valid = np.arange(n) < (n - 30)
        X = X[valid]
        y = y[valid]
        dates = dates[valid]

    return X, y, dates
