import os
import re
import time
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cslib import fetch_data, convert_to_ts, engineer_features
from logger import update_train_log, update_predict_log

MODEL_DIR = "models"
MODEL_VERSION = 0.1
MODEL_VERSION_NOTE = "RandomForestRegressor baseline for AAVAIL 30-day revenue forecasting"


def _train_single(ts_df, country, test=False):
    time_start = time.time()
    X, y, dates = engineer_features(ts_df, training=True)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, shuffle=True, random_state=42)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1))
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    rmse = round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 2)

    os.makedirs(MODEL_DIR, exist_ok=True)
    prefix = "test" if test else "sl"
    saved_model = os.path.join(MODEL_DIR, f"{prefix}-{country}-{str(MODEL_VERSION).replace('.', '_')}.joblib")
    joblib.dump(pipe, saved_model)

    runtime = time.strftime("%H:%M:%S", time.gmtime(time.time() - time_start))
    update_train_log(
        tag=country,
        date_range=(str(dates[0])[:10], str(dates[-1])[:10]),
        eval_test={"rmse": rmse},
        runtime=runtime,
        model_version=MODEL_VERSION,
        model_version_note=MODEL_VERSION_NOTE,
        test=test
    )
    return saved_model, rmse


def model_train(data_dir="cs-train", test=False):
    df = fetch_data(data_dir)
    top_countries = df.groupby("country")["price"].sum().nlargest(10).index.tolist()
    targets = ["all"] + top_countries
    if test:
        targets = targets[:2]

    results = {}
    for country in targets:
        ts_df = convert_to_ts(df, country=country)
        path, rmse = _train_single(ts_df, country, test=test)
        results[country] = {"model_path": path, "rmse": rmse}
    return results


def model_load(prefix="sl", data_dir="cs-train"):
    if not os.path.isdir(MODEL_DIR):
        raise Exception(f"Model directory '{MODEL_DIR}' does not exist.")
    models = {}
    for f in os.listdir(MODEL_DIR):
        if re.search(f"^{prefix}-.*\.joblib$", f):
            country = f.split("-")[1]
            models[country] = joblib.load(os.path.join(MODEL_DIR, f))

    all_data = {}
    if os.path.isdir(data_dir):
        df = fetch_data(data_dir)
        for country in models.keys():
            all_data[country] = convert_to_ts(df, country=country)
    return all_data, models


def model_predict(country, year, month, day, all_models=None, all_data=None, test=False):
    time_start = time.time()
    country_key = country.lower().replace(" ", "_")
    target_date = f"{year}-{int(month):02d}-{int(day):02d}"

    if all_models is None or all_data is None:
        prefix = "test" if test else "sl"
        all_data, all_models = model_load(prefix=prefix)

    if country_key not in all_models:
        raise Exception(f"Model for country '{country_key}' not found. Available: {list(all_models.keys())}")

    ts_df = all_data[country_key]
    X, _, dates = engineer_features(ts_df, training=False)
    date_strs = [str(d)[:10] for d in dates]
    idx = date_strs.index(target_date) if target_date in date_strs else len(date_strs) - 1

    model = all_models[country_key]
    y_pred = model.predict(X.iloc[[idx]])

    runtime = time.strftime("%H:%M:%S", time.gmtime(time.time() - time_start))
    update_predict_log(country_key, y_pred.tolist(), None, target_date, runtime, MODEL_VERSION, test=test)
    return {"y_pred": [round(float(y_pred[0]), 2)], "y_proba": None, "target_date": target_date, "country": country_key}
