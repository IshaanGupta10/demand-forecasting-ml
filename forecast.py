"""Demand forecasting: synthetic daily demand, lag/calendar features,
chronological validation, baseline vs ML models.

Run: python3 forecast.py
Outputs: results.md, plots/forecast_vs_actual.png, plots/feature_importance.png
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
TEST_DAYS = 90
LAGS = [1, 7, 14, 28]
WINDOWS = [7, 28]

def generate_demand(days=1095, seed=SEED):
    """Synthetic daily demand: trend + weekly/yearly seasonality + holidays + noise."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=days, freq="D")
    t = np.arange(days)
    trend = 500 + 0.25 * t
    weekly = 60 * np.sin(2 * np.pi * dates.dayofweek / 7) + np.where(dates.dayofweek >= 5, 45, 0)
    yearly = 90 * np.sin(2 * np.pi * (dates.dayofyear - 30) / 365.25)
    holiday = np.where(np.isin(dates.strftime("%m-%d"),
                                ["01-01", "12-25", "12-31", "07-04"]), 140, 0)
    noise = rng.normal(0, 22, days)
    demand = np.maximum(trend + weekly + yearly + holiday + noise, 0)
    return pd.DataFrame({"date": dates, "demand": demand.round(1)})

def add_features(df):
    """Calendar + lag + rolling features. Rolling stats are shifted by 1 day
    so a row never sees its own (or future) demand."""
    out = df.copy()
    out["dayofweek"] = out["date"].dt.dayofweek
    out["month"] = out["date"].dt.month
    out["dayofyear"] = out["date"].dt.dayofyear
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)
    out["is_holiday"] = out["date"].dt.strftime("%m-%d").isin(
        ["01-01", "12-25", "12-31", "07-04"]).astype(int)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7)
    out["doy_sin"] = np.sin(2 * np.pi * out["dayofyear"] / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * out["dayofyear"] / 365.25)
    for lag in LAGS:
        out[f"lag_{lag}"] = out["demand"].shift(lag)
    shifted = out["demand"].shift(1)
    for window in WINDOWS:
        out[f"rolling_mean_{window}"] = shifted.rolling(window).mean()
        out[f"rolling_std_{window}"] = shifted.rolling(window).std()
    return out.dropna().reset_index(drop=True)

FEATURES = ["dayofweek", "month", "dayofyear", "is_weekend", "is_holiday",
            "dow_sin", "dow_cos", "doy_sin", "doy_cos"] + \
           [f"lag_{lag}" for lag in LAGS] + \
           [f"rolling_mean_{w}" for w in WINDOWS] + \
           [f"rolling_std_{w}" for w in WINDOWS]

def metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    return {"MAE": mae, "RMSE": rmse, "MAPE %": mape}

def main():
    here = Path(__file__).parent
    df = add_features(generate_demand())
    train, test = df.iloc[:-TEST_DAYS], df.iloc[-TEST_DAYS:]
    x_train, y_train = train[FEATURES], train["demand"]
    x_test, y_test = test[FEATURES], test["demand"]

    models = {
        "Seasonal naive (lag 7)": None,
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=SEED),
        "Gradient Boosting": GradientBoostingRegressor(random_state=SEED),
    }
    predictions, scores = {}, {}
    for name, model in models.items():
        if model is None:
            pred = test["lag_7"].to_numpy()
        else:
            model.fit(x_train, y_train)
            pred = model.predict(x_test)
        predictions[name] = pred
        scores[name] = metrics(y_test, pred)

    table = pd.DataFrame(scores).T.round(2)
    print(f"Train rows: {len(train)}, test rows: {len(test)} (last {TEST_DAYS} days)")
    print(table.to_string())

    best = table["MAE"].idxmin()
    (here / "plots").mkdir(exist_ok=True)
    plt.figure(figsize=(11, 4.5))
    plt.plot(test["date"], y_test, label="Actual", linewidth=1.6)
    for name in ["Seasonal naive (lag 7)", best]:
        plt.plot(test["date"], predictions[name], label=name, linewidth=1.2)
    plt.title("Demand forecast vs actual (held-out 90 days, synthetic data)")
    plt.ylabel("Demand"); plt.legend(); plt.tight_layout()
    plt.savefig(here / "plots" / "forecast_vs_actual.png", dpi=130)
    plt.close()

    forest = models["Random Forest"]
    importance = pd.Series(forest.feature_importances_, index=FEATURES).sort_values()
    plt.figure(figsize=(8, 5))
    importance.plot(kind="barh")
    plt.title("Random Forest feature importance")
    plt.tight_layout()
    plt.savefig(here / "plots" / "feature_importance.png", dpi=130)
    plt.close()

    lines = ["# Results (synthetic data, generated by forecast.py)", "",
             f"Chronological split: {len(train)} train days, last {TEST_DAYS} days held out.",
             "", "| Model | MAE | RMSE | MAPE % |", "|---|---|---|---|"]
    for name, row in table.iterrows():
        lines.append(f"| {name} | {row['MAE']:.2f} | {row['RMSE']:.2f} | {row['MAPE %']:.2f} |")
    lines += ["", f"Best model by MAE: **{best}**.",
              "", "Top Random Forest features: " +
              ", ".join(importance.sort_values(ascending=False).head(5).index) + ".",
              "", "Note: synthetic series generated in code; metrics demonstrate "
              "methodology, not real-world performance."]
    (here / "results.md").write_text("\n".join(lines) + "\n")
    print("Wrote results.md and plots/")
    return table

if __name__ == "__main__":
    main()
