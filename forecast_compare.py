"""
timeseries-forecasting-lab
Compares ARIMA, Prophet, and LSTM for forecasting contact-center call volume.
Logs every run's params/metrics/artifacts to MLflow (local, free).

Run: python3 forecast_compare.py
Then: mlflow ui   (view results at http://localhost:5000)
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow

from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from tensorflow import keras
from tensorflow.keras import layers

mlflow.set_experiment("call-volume-forecasting")

# ---------- Load data ----------
df = pd.read_csv("call_volume_data.csv", parse_dates=["ds"])
train_size = len(df) - 30          # hold out last 30 days for evaluation
train, test = df.iloc[:train_size], df.iloc[train_size:]
y_train, y_test = train["y"].values, test["y"].values

results = {}


def evaluate(name, preds):
    mape = mean_absolute_percentage_error(y_test, preds) * 100
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    results[name] = {"MAPE": mape, "RMSE": rmse, "preds": preds}
    print(f"{name:10s} | MAPE: {mape:6.2f}%  RMSE: {rmse:7.2f}")
    return mape, rmse


# ---------- 1. ARIMA ----------
with mlflow.start_run(run_name="ARIMA"):
    order = (2, 1, 2)
    model = ARIMA(y_train, order=order).fit()
    preds = model.forecast(steps=len(test))
    mape, rmse = evaluate("ARIMA", preds)
    mlflow.log_params({"model": "ARIMA", "order": order})
    mlflow.log_metrics({"MAPE": mape, "RMSE": rmse})

# ---------- 2. Prophet ----------
with mlflow.start_run(run_name="Prophet"):
    m = Prophet(weekly_seasonality=True, yearly_seasonality=True)
    m.fit(train[["ds", "y"]])
    future = m.make_future_dataframe(periods=len(test))
    forecast = m.predict(future)
    preds = forecast["yhat"].values[-len(test):]
    mape, rmse = evaluate("Prophet", preds)
    mlflow.log_params({"model": "Prophet", "weekly_seasonality": True, "yearly_seasonality": True})
    mlflow.log_metrics({"MAPE": mape, "RMSE": rmse})

# ---------- 3. LSTM ----------
with mlflow.start_run(run_name="LSTM"):
    WINDOW = 14
    series = y_train.astype(float)
    mean_, std_ = series.mean(), series.std()
    norm = (series - mean_) / std_

    X, y = [], []
    for i in range(len(norm) - WINDOW):
        X.append(norm[i:i + WINDOW])
        y.append(norm[i + WINDOW])
    X, y = np.array(X)[..., None], np.array(y)

    model = keras.Sequential([
        layers.Input(shape=(WINDOW, 1)),
        layers.LSTM(32, activation="tanh"),
        layers.Dense(16, activation="relu"),
        layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    history = model.fit(X, y, epochs=30, batch_size=16, verbose=0)

    # Rolling forecast for the 30 held-out days
    window = norm[-WINDOW:].tolist()
    preds_norm = []
    for _ in range(len(test)):
        x_in = np.array(window[-WINDOW:])[None, :, None]
        p = model.predict(x_in, verbose=0)[0, 0]
        preds_norm.append(p)
        window.append(p)
    preds = np.array(preds_norm) * std_ + mean_

    mape, rmse = evaluate("LSTM", preds)
    mlflow.log_params({"model": "LSTM", "window": WINDOW, "epochs": 30, "units": 32})
    mlflow.log_metrics({"MAPE": mape, "RMSE": rmse, "final_train_loss": history.history["loss"][-1]})

# ---------- Comparison plot ----------
plt.figure(figsize=(12, 5))
plt.plot(test["ds"], y_test, label="Actual", color="black", linewidth=2)
for name in ["ARIMA", "Prophet", "LSTM"]:
    plt.plot(test["ds"], results[name]["preds"], label=f"{name} (MAPE {results[name]['MAPE']:.1f}%)")
plt.legend()
plt.title("Call Volume Forecast: ARIMA vs Prophet vs LSTM (30-day holdout)")
plt.xlabel("Date")
plt.ylabel("Daily Call Volume")
plt.tight_layout()
plt.savefig("forecast_comparison.png", dpi=120)

print("\nSaved comparison chart: forecast_comparison.png")
print("\nSummary:")
for name, r in results.items():
    print(f"  {name:10s} MAPE={r['MAPE']:.2f}%  RMSE={r['RMSE']:.2f}")
best = min(results, key=lambda k: results[k]["MAPE"])
print(f"\nBest model on this holdout: {best}")
