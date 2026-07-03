# timeseries-forecasting-lab

Phase 1 of the ML Engineer skills-build track (Manulife / RBC Borealis alignment).
Compares **ARIMA**, **Prophet**, and **LSTM** for daily time-series forecasting, with
experiment tracking in **MLflow**.

## Why this project exists
Both Manulife and RBC Borealis job postings name time-series forecasting and MLOps
tooling explicitly. This lab builds that skill on a realistic, fully-documented
**synthetic** dataset (no real company or customer data used).

## Dataset
`generate_data.py` creates 730 days of synthetic daily contact-center call volume with:
- weekly seasonality (weekday vs weekend)
- yearly seasonality + a December holiday spike
- an upward business-growth trend
- random noise and occasional outlier/outage days

This mirrors the structure of the Kaggle M5 forecasting competition dataset, without
needing external downloads.

## Models compared
| Model   | Library      | Notes |
|---------|-------------|-------|
| ARIMA   | statsmodels | Classical statistical baseline, order=(2,1,2) |
| Prophet | prophet     | Facebook/Meta's additive model, handles seasonality natively |
| LSTM    | TensorFlow/Keras | 14-day sliding window, rolling multi-step forecast |

**Evaluation:** last 30 days held out. Metrics: MAPE and RMSE.

## Latest run results
| Model   | MAPE   | RMSE   |
|---------|--------|--------|
| ARIMA   | 26.40% | 151.29 |
| Prophet | 12.78% |  65.38 |
| LSTM    | 14.73% | 111.80 |

Prophet won this holdout — expected, since it explicitly models the weekly/yearly
seasonality baked into the data. This is a legitimate, explainable result to discuss
in an interview: *"Prophet outperformed because it directly models the seasonal
components present in the data; ARIMA needed more manual differencing/order tuning;
LSTM would likely close the gap with more data or hyperparameter tuning."*

![Forecast comparison](forecast_comparison.png)

## How to run
```bash
pip install -r requirements.txt
python3 generate_data.py        # creates call_volume_data.csv
python3 forecast_compare.py     # trains all 3 models, logs to MLflow, saves chart
mlflow ui                       # view experiment tracking at localhost:5000
```

## What this demonstrates (for interviews/resume)
- Time-series forecasting: ARIMA, Prophet, LSTM implemented and benchmarked
- Model evaluation rigor: MAPE/RMSE, held-out test period, comparative analysis
- MLOps: experiment tracking with MLflow (params, metrics, per-run logging)
- Honest framing: this is a personal-project/self-study artifact using synthetic
  data — not production experience. Frame it that way in interviews.

## Next steps (this lab, future sessions)
- [ ] Add `evidently` drift detection on a simulated "new month" of data
- [ ] Register the best model (Prophet) in MLflow Model Registry
- [ ] Extend into `contact-center-ai`: add XGBoost escalation-risk classifier
      (Phase 2) and a ChromaDB + HuggingFace RAG summary layer (Phase 4)
- [ ] Push to `github.com/fa1829/career-depot` under `ml-projects/timeseries-forecasting-lab/`
