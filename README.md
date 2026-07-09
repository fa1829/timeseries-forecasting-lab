# timeseries-forecasting-lab

A forecasting lab that builds and benchmarks three different approaches to
predicting a daily operational metric — a classical statistical model (**ARIMA**),
a decomposable additive model (**Prophet**), and a neural sequence model
(**LSTM**) — and compares them on the same held-out data with the same metrics,
tracking every run in **MLflow**. The goal is not a single model but a rigorous,
reproducible comparison that shows *why* one approach wins on a given dataset.

The project is self-contained: it generates a synthetic daily time series, trains
all three models, evaluates them on a common holdout, produces a comparison chart,
and logs each run's parameters and metrics.

---

## Table of contents

1. [Background: the problem and why it matters](#1-background)
2. [The three modelling approaches](#2-the-three-modelling-approaches)
3. [Core concepts](#3-core-concepts)
4. [Glossary](#4-glossary)
5. [Repository contents](#5-repository-contents)
6. [Dataset](#6-dataset)
7. [Procedure: running the lab](#7-procedure)
8. [Results](#8-results)
9. [Where this applies in practice](#9-where-this-applies-in-practice)
10. [Design notes and limitations](#10-design-notes-and-limitations)
11. [Requirements](#11-requirements)
12. [Possible extensions](#12-possible-extensions)
13. [Further reading](#13-further-reading)

---

## 1. Background

### The problem

Many operations face the same recurring question: *given the history of a number
over time, what will it be tomorrow, next week, next month?* A call centre
forecasting daily volume to plan staffing, a retailer forecasting demand to plan
inventory, a utility forecasting load to balance supply — all are the same
underlying task. This is **time-series forecasting**: data indexed by time, where
order matters and past values inform future ones (unlike a table of records where
row order is meaningless).

The value of a model over a manual spreadsheet extrapolation is a **measurable,
defensible error rate** that can be tested, compared across methods, retrained as
new data arrives, and monitored for drift. This lab demonstrates that discipline
end to end.

### What this project is

A benchmark of three forecasting philosophies on one synthetic dataset, evaluated
identically. Running several fundamentally different models against the same data
and the same holdout — rather than adopting one library by default — is standard
practice: a model choice should be justified by numbers, not assumption.

---

## 2. The three modelling approaches

| Model | Type | Idea |
|---|---|---|
| **ARIMA** | Classical statistical | Assumes the next value is a mathematical function of recent past values and past forecast errors. Fast, interpretable, needs little data; a long-standing industry baseline. |
| **Prophet** | Decomposable additive | Models the series explicitly as `trend + seasonality + holiday effects`, fitting each component separately. Built to handle strong human-driven seasonality (weekday/weekend, holidays) robustly with minimal tuning. |
| **LSTM** | Deep learning | A recurrent neural network with internal "memory" that learns which past time steps matter for predicting the next, without being told the seasonal structure. More flexible, but needs more data and tuning to excel. |

Comparing all three on identical data and an identical holdout is the core of the
lab: it makes the tradeoffs between the approaches concrete and measurable.

---

## 3. Core concepts

These concepts explain the models and the evaluation; reading them makes the rest
of the README straightforward.

**Stationarity.** A time series is *stationary* if its statistical properties (mean,
variance) do not drift over time. Classical models such as ARIMA assume this, which
is what *differencing* — the "I" (Integrated) in ARIMA — achieves: repeatedly
subtracting each value from the previous one until any trend flattens out.

**Autocorrelation.** The correlation of a series with a lagged version of itself
(today versus yesterday, today versus last week). ARIMA's `p` and `q` parameters
essentially encode how many lagged values and past errors matter, and are inspected
in practice with autocorrelation (ACF/PACF) plots.

**Decomposition.** Any time series can be viewed as `trend + seasonality +
residual`. Prophet makes this decomposition explicit and additive. It is the single
most useful mental model for forecasting, regardless of which model is ultimately
chosen.

**Sequence modelling and recurrence.** An LSTM processes a sequence step by step,
maintaining a hidden state updated at each step, which lets it capture long-range
dependencies that simpler models miss. The "long short-term memory" name refers to
internal gates that control what is remembered versus forgotten — the mechanism
that solves the "vanishing gradient" problem of earlier recurrent networks.

**The bias–variance tradeoff, applied here.** ARIMA has few parameters — higher
bias, lower variance: stable but potentially oversimplified. LSTM has many
parameters — lower bias, higher variance: flexible but prone to overfitting on
small data. Prophet sits in between, with explicit structure, which is why a
decomposable model often performs best on small-to-medium business series with
clear seasonality.

**Evaluation metrics.** MAPE and RMSE answer different questions. **MAPE** is
scale-free, so it compares cleanly across series of different magnitudes, but it is
undefined at zero and skewed by very small actual values. **RMSE** is
scale-dependent and, because it squares errors, penalizes large misses more heavily
— preferable when big errors are especially costly. Knowing when to prefer one over
the other is part of evaluating a forecast properly.

---

## 4. Glossary

| Term | Meaning |
|---|---|
| **Time series** | Data points ordered by time (daily volume, daily sales, hourly temperature). |
| **Trend** | The slow, long-term direction of the data — rising, falling, or flat. |
| **Seasonality** | A repeating pattern tied to a calendar cycle — weekly (weekday vs weekend), yearly (a December peak). |
| **Stationarity** | A series whose statistical properties do not change over time; required by ARIMA, achieved by differencing. |
| **ARIMA (p, d, q)** | AutoRegressive Integrated Moving Average: `p` = past values used, `d` = differencing applied for stationarity, `q` = past errors corrected for. |
| **Prophet** | An additive forecasting model (from Meta) fitting trend, seasonality, and holidays separately, robust to missing data and outliers. |
| **LSTM** | Long Short-Term Memory: a recurrent neural network able to retain information across many time steps. |
| **Sliding window** | The scheme for feeding sequences to the LSTM — e.g. use the last 14 days to predict day 15, then slide forward one day and repeat. |
| **MAPE** | Mean Absolute Percentage Error: average of `|actual − predicted| / actual`, as a percentage; scale-free. |
| **RMSE** | Root Mean Squared Error: square root of the mean squared error, in the data's own units; penalizes large errors. |
| **Holdout / test set** | Data withheld from training, used to check genuine generalization; here, the last 30 days. |
| **MLflow** | An experiment-tracking tool that logs each run's parameters, metrics, and artifacts for reproducible comparison. |
| **MLOps** | Treating model training as reproducible software engineering — versioning data, code, parameters, and results — rather than as one-off notebook runs. |

---

## 5. Repository contents

```
timeseries-forecasting-lab/
├── generate_data.py         # Generates the synthetic daily time series
├── forecast_compare.py      # Trains ARIMA, Prophet, LSTM; evaluates; logs to MLflow
├── call_volume_data.csv      # Generated dataset (produced by generate_data.py)
├── forecast_comparison.png   # Output: forecast-vs-actual comparison chart
├── requirements.txt          # Python dependencies
├── README.md
└── .gitignore
```

A `venv/` (virtual environment) and `mlflow.db` (MLflow tracking store) are created
at runtime and excluded from version control.

---

## 6. Dataset

`generate_data.py` produces a synthetic daily time series shaped to resemble real
operational data, with:

- a slow upward **trend** (gradual growth),
- **weekly seasonality** (weekdays busier than weekends),
- **yearly seasonality** including a seasonal peak,
- random **noise** and occasional **outlier** days.

This structure mirrors the statistical shape of real demand/volume data — the
patterns the three models are meant to capture — without using any real data. A
fixed random seed makes the dataset reproducible.

---

## 7. Procedure

The lab runs in a Python environment (including WSL on Windows).

### Step 1 — Confirm Python and create an isolated environment

Python 3.10–3.12 is recommended. On a fresh system the tooling can be installed
with:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip build-essential python3-dev
```

`build-essential` and `python3-dev` are worth installing up front because Prophet
and TensorFlow may compile components on first install.

Create and activate a virtual environment:

```bash
cd timeseries-forecasting-lab
python3 -m venv venv
source venv/bin/activate
```

The prompt should now show `(venv)`. Every command below assumes the environment is
active; reactivate it with `source venv/bin/activate` in any new terminal.

### Step 2 — Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Prophet compiles a model component on first import, which can take a few minutes —
this is expected, not a hang.

### Step 3 — Generate the dataset

```bash
python3 generate_data.py
```

This writes `call_volume_data.csv`.

### Step 4 — Train, evaluate, and compare

```bash
python3 forecast_compare.py
```

This trains ARIMA, Prophet, and LSTM, evaluates each on the last 30 days (the
holdout), prints MAPE and RMSE for all three, logs each run to MLflow, and writes
`forecast_comparison.png` overlaying every forecast against the actual values.

### Step 5 — Inspect experiment tracking (optional)

```bash
mlflow ui
```

Opening the reported local URL shows all three runs side by side with their logged
parameters and metrics — the record that makes the comparison reproducible.

---

## 8. Results

On the 30-day holdout, the three models produced:

| Model | MAPE | RMSE |
|---|---|---|
| ARIMA | 26.4% | 151.3 |
| **Prophet** | **12.8%** | **65.4** |
| LSTM | 14.7% | 111.8 |

Prophet performed best on this dataset — an expected and explainable outcome, since
the synthetic data contains strong weekly and yearly seasonality that Prophet models
explicitly, while ARIMA required more manual differencing and order tuning to
capture the same structure, and the LSTM would likely close the gap given more data
or further tuning. The comparison chart (`forecast_comparison.png`) shows each
model's forecast against the actual values over the holdout period.

The point of the lab is this comparison: the winning model is justified by the
numbers and by an understanding of *why* it fits this data, rather than chosen by
default.

---

## 9. Where this applies in practice

The same pattern — forecast a daily or weekly operational metric, benchmark a
statistical model against a decomposable model against a neural model, and track the
experiments — recurs across industries:

- **Retail and e-commerce:** forecasting product demand to plan inventory and avoid
  stockouts or overstock.
- **Customer support:** forecasting ticket or call volume to plan staffing.
- **Financial services:** forecasting transaction, claims, or cash-flow volumes.
- **Utilities:** forecasting electricity or water demand to balance supply.
- **Healthcare operations:** forecasting patient admissions to plan capacity.

In each case the value is a measurable, defensible error rate in place of manual
extrapolation, a model that can be retrained as new data arrives, and one that can
be monitored for drift when real-world patterns change — the monitoring-and-retraining
discipline that MLOps tooling such as MLflow exists to support.

---

## 10. Design notes and limitations

The dataset is synthetic and deliberately well-structured, which makes the seasonal
patterns clear and the comparison clean; real operational series are noisier, and
the achievable error rates would differ. The models use reasonable default
configurations rather than exhaustively tuned ones — the objective is a correct,
reproducible comparison pipeline, not a maximally optimized single model. Prophet's
advantage here follows directly from the data containing the kind of explicit
seasonality it is designed for; on data with different structure, the ranking could
change, which is precisely why benchmarking multiple approaches is the point.

This project shares its MLflow-based experiment discipline with related
classification work; together they cover the two most common applied-ML task types —
forecasting a continuous value over time and classifying a discrete outcome from
structured features.

---

## 11. Requirements

- Python 3.10–3.12 (including WSL on Windows).
- Build tooling (`build-essential`, `python3-dev`) for compiling Prophet/TensorFlow
  components on first install.
- Dependencies in `requirements.txt`: pandas, numpy, matplotlib, scikit-learn,
  statsmodels, prophet, tensorflow-cpu, mlflow.

---

## 12. Possible extensions

- Add drift detection (for example with Evidently) to flag when a new period's data
  diverges from the training distribution and the model should be retrained.
- Register the best model in the MLflow Model Registry to demonstrate a model
  lifecycle.
- Add exogenous regressors (for example known holidays or promotions) to Prophet and
  ARIMA to test whether external signals improve accuracy.
- Add rolling-origin (walk-forward) cross-validation for a more robust performance
  estimate than a single holdout.
- Tune the LSTM (window length, layers, epochs) to test how far the gap to Prophet
  can be closed.

---

## 13. Further reading

- **Book:** *Forecasting: Principles and Practice* (Hyndman & Athanasopoulos), free
  at otexts.com/fpp3 — the standard, readable reference for ARIMA and decomposition.
- **Book:** *Time Series Analysis and Its Applications* (Shumway & Stoffer) — a more
  mathematical treatment.
- **Paper:** Taylor & Letham, *"Forecasting at Scale"* (2018) — the original Prophet
  paper.
- **Course:** Fast.ai's *Practical Deep Learning* — an approachable introduction to
  the sequence modelling behind LSTMs.

---

## License

Released under the MIT License. See [LICENSE](LICENSE) for details.
