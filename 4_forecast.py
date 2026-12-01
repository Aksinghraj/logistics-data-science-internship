"""
Week 3: forecast daily flight demand 7 days ahead for each New York airport.
Demand measure: number of flights SCHEDULED per day (a proxy for transport demand).
Input : flights_clean.csv.gz (from Week 1)
Output: daily_demand.csv, forecast_predictions.csv, forecast_results.txt,
        demand_model.joblib, fc_*.png
Run   : python 4_forecast.py
"""
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import ParameterGrid, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

SEED, HORIZON = 42, 7
TEST_START = pd.Timestamp("2013-10-01")

# ---------- 1. Build the daily demand series ----------
flights = pd.read_csv("flights_clean.csv.gz", usecols=["origin", "sched_departure"],
                      parse_dates=["sched_departure"])
flights["date"] = flights["sched_departure"].dt.normalize()
daily = flights.groupby(["origin", "date"]).size().rename("demand").reset_index()
full = pd.MultiIndex.from_product(
    [sorted(daily.origin.unique()), pd.date_range("2013-01-01", "2013-12-31")], names=["origin", "date"])
assert len(full) == len(daily), "There are missing days in the series"
daily = daily.set_index(["origin", "date"]).reindex(full).reset_index()
daily.to_csv("daily_demand.csv", index=False)

# ---------- 2. Feature engineering ----------
# US holidays and holiday-period dates known in advance
HOLIDAYS = pd.to_datetime(["2013-01-01", "2013-01-21", "2013-02-18", "2013-03-31", "2013-05-27",
    "2013-07-04", "2013-09-02", "2013-10-14", "2013-11-11", "2013-11-28", "2013-11-29",
    "2013-12-24", "2013-12-25", "2013-12-31"])
daily["weekday"] = daily["date"].dt.dayofweek
daily["is_holiday"] = daily["date"].isin(HOLIDAYS).astype(int)
daily["days_to_holiday"] = daily["date"].map(lambda d: min(min(abs((d - h).days) for h in HOLIDAYS), 7))

# Past demand: every lag is at least 7 days, so it is known when the forecast is made
g = daily.groupby("origin")["demand"]
for lag in [7, 14, 21, 28]:
    daily[f"lag_{lag}"] = g.shift(lag)
daily["same_weekday_mean"] = daily[["lag_7", "lag_14", "lag_21", "lag_28"]].mean(axis=1)
daily["recent_week_mean"] = g.transform(lambda s: s.shift(HORIZON).rolling(7).mean())
data = daily.dropna().reset_index(drop=True)          # first 28 days have no full history

NUM = ["is_holiday", "days_to_holiday", "lag_7", "lag_14", "lag_21", "lag_28",
       "same_weekday_mean", "recent_week_mean"]
CAT = ["origin", "weekday"]
FEATURES = NUM + CAT

# ---------- 3. Time-based split: train on the past, test on the future ----------
train = data[data.date < TEST_START].reset_index(drop=True)
test = data[data.date >= TEST_START].reset_index(drop=True)
train_dates = np.sort(train.date.unique())
folds = list(TimeSeriesSplit(n_splits=5, test_size=28).split(train_dates))

# The model learns the CHANGE from the recent same-weekday average
def fit(model, rows):
    prep = ColumnTransformer([("num", StandardScaler(), NUM),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    pipe = Pipeline([("prep", prep), ("model", model)])
    pipe.fit(rows[FEATURES], rows["demand"] - rows["same_weekday_mean"])
    return pipe

def predict(pipe, rows):
    return rows["same_weekday_mean"].values + pipe.predict(rows[FEATURES])

# ---------- 4. Model selection with rolling time-series validation ----------
candidates = {
    "Ridge regression": (Ridge, {"alpha": [.1, 1, 10, 50]}),
    "Decision tree": (DecisionTreeRegressor, {"max_depth": [3, 5, 7], "min_samples_leaf": [5, 15], "random_state": [SEED]}),
    "Random forest": (RandomForestRegressor, {"n_estimators": [300], "max_depth": [5, 10], "min_samples_leaf": [3, 10], "random_state": [SEED]}),
    "Gradient boosting": (GradientBoostingRegressor, {"n_estimators": [100, 300], "max_depth": [2, 3], "learning_rate": [.03, .1], "random_state": [SEED]}),
}
BASELINES = {"Last week (baseline)": "lag_7", "4-week weekday average (baseline)": "same_weekday_mean"}

def cv_mae(predict_fold):
    scores = []
    for fit_idx, val_idx in folds:
        past = train[train.date.isin(train_dates[fit_idx])]
        future = train[train.date.isin(train_dates[val_idx])]
        scores.append(mean_absolute_error(future.demand, predict_fold(past, future)))
    return np.mean(scores)

cv_rows, chosen = [], {}
for name, col in BASELINES.items():
    cv_rows.append({"Model": name, "CV_MAE": cv_mae(lambda p, f: f[col]), "Settings": "-"})
for name, (cls, grid) in candidates.items():
    results = [(cv_mae(lambda p, f: predict(fit(cls(**s), p), f)), i, s) for i, s in enumerate(ParameterGrid(grid))]
    score, _, settings = min(results)
    chosen[name] = (cls, settings)
    cv_rows.append({"Model": name, "CV_MAE": score,
                    "Settings": str({k: v for k, v in settings.items() if k != "random_state"})})
cv_table = pd.DataFrame(cv_rows)
best_name = cv_table[cv_table.Model.isin(candidates)].sort_values("CV_MAE").iloc[0]["Model"]

# ---------- 5. Final evaluation on unseen October-December ----------
def metrics(actual, forecast):
    err = forecast - actual
    return {"MAE": mean_absolute_error(actual, forecast),
            "RMSE": mean_squared_error(actual, forecast) ** .5,
            "MAPE_pct": (err.abs() / actual).mean() * 100,
            "Bias": err.mean(), "R2": r2_score(actual, forecast)}

models = {n: fit(cls(**s), train) for n, (cls, s) in chosen.items()}
preds = {n: test[c] for n, c in BASELINES.items()}
preds.update({n: pd.Series(predict(m, test), index=test.index) for n, m in models.items()})
test_table = pd.DataFrame({n: metrics(test.demand, p) for n, p in preds.items()}).T

out = test[["origin", "date", "demand", "is_holiday"]].copy()
out["forecast"] = preds[best_name].round(1)
out["baseline_last_week"] = test["lag_7"]
out["abs_error"] = (out.forecast - out.demand).abs()
out["baseline_abs_error"] = (out.baseline_last_week - out.demand).abs()
out.to_csv("forecast_predictions.csv", index=False)
by_airport = out.groupby("origin")[["demand", "abs_error", "baseline_abs_error"]].mean()
out["day_type"] = np.where(out.is_holiday == 1, "Holiday date", "Other date")
by_day = out.groupby("day_type")[["abs_error", "baseline_abs_error"]].mean()
by_day["rows"] = out.groupby("day_type").size()
worst = out.nlargest(8, "abs_error")[["origin", "date", "demand", "forecast", "abs_error"]]
importance = permutation_importance(models[best_name], test[FEATURES],
    test.demand - test.same_weekday_mean, scoring="neg_mean_absolute_error",
    n_repeats=30, random_state=SEED)
importance = pd.Series(importance.importances_mean, index=FEATURES).sort_values(ascending=False)

# ---------- 6. Charts ----------
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#555555"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
def save(fig, name):
    fig.tight_layout(); fig.savefig(name, dpi=170); plt.close(fig)

fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
for ax, (origin, s) in zip(axes, daily.groupby("origin")):
    ax.plot(s.date, s.demand, color=BLUE, linewidth=.8)
    ax.axvline(TEST_START, color=GREY, linestyle="--")
    ax.set(title=f"{origin}: scheduled flights per day (dashed line: test period starts)")
save(fig, "fc_1_history.png")

pattern = daily.groupby(["weekday", "origin"]).demand.mean().unstack()
fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharey=True)
for ax, origin in zip(axes, pattern.columns):
    ax.bar(["M", "T", "W", "T ", "F", "S", "S "], pattern[origin], color=BLUE); ax.set_title(origin)
axes[0].set_ylabel("Average flights (Mon to Sun)")
save(fig, "fc_2_weekday.png")

fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True)
for ax, (origin, s) in zip(axes, out.groupby("origin")):
    ax.plot(s.date, s.demand, color=BLUE, linewidth=1.8, label="Actual")
    ax.plot(s.date, s.forecast, color=ORANGE, linestyle="--", linewidth=1.5, label=f"Forecast ({best_name})")
    ax.set(title=origin, ylabel="Flights")
axes[0].legend(loc="lower left", ncol=2)
save(fig, "fc_3_actual_vs_forecast.png")

fig, ax = plt.subplots(figsize=(5.6, 4.8))
ax.scatter(out.demand, out.forecast, s=14, alpha=.6, color=BLUE)
lim = [min(out.demand.min(), out.forecast.min()) - 5, max(out.demand.max(), out.forecast.max()) + 5]
ax.plot(lim, lim, color=GREY, linestyle="--", label="Perfect forecast")
ax.set(xlabel="Actual flights", ylabel="Forecast flights", xlim=lim, ylim=lim, title="Forecast against actual (test)")
ax.legend(); save(fig, "fc_4_scatter.png")

fig, ax = plt.subplots(figsize=(8, 3.6))
for origin, s in out.groupby("origin"):
    ax.scatter(s.date, s.forecast - s.demand, s=12, label=origin, marker={"EWR": "o", "JFK": "s", "LGA": "^"}[origin],
               color={"EWR": BLUE, "JFK": ORANGE, "LGA": "#1baf7a"}[origin])
ax.axhline(0, color=GREY); ax.legend(ncol=3)
ax.set(title="Forecast error over time (forecast minus actual)", ylabel="Flights")
save(fig, "fc_5_errors.png")

fig, ax = plt.subplots(figsize=(8, 3.6))
t = test_table.MAE.sort_values(ascending=False)
ax.barh(t.index, t.values, color=BLUE)
for i, v in enumerate(t.values): ax.text(v + .1, i, f"{v:.1f}", va="center")
ax.set(title="Test error by model (lower is better)", xlabel="Mean absolute error (flights per day)")
save(fig, "fc_6_model_comparison.png")

fig, ax = plt.subplots(figsize=(8, 3.8))
ax.barh([f.replace("_", " ") for f in importance.index[::-1]], importance.values[::-1], color=BLUE)
ax.set(title=f"Feature importance: {best_name}", xlabel="Increase in test error when shuffled (flights)")
save(fig, "fc_7_importance.png")

joblib.dump({"model": models[best_name], "features": FEATURES,
             "note": "Add same_weekday_mean to the model output"}, "demand_model.joblib")
text = "\n".join([
    f"Daily rows: {len(daily)}  Used: {len(data)}  Train: {len(train)} ({train.date.min().date()} to {train.date.max().date()})"
    f"  Test: {len(test)} ({test.date.min().date()} to {test.date.max().date()})",
    "\nDEMAND BY AIRPORT\n" + daily.groupby("origin").demand.describe().round(2).to_string(),
    "\nWEEKDAY AVERAGE (0=Monday)\n" + pattern.round(1).to_string(),
    "\nCROSS-VALIDATION\n" + cv_table.round(3).to_string(index=False),
    f"\nSelected model: {best_name}",
    "\nTEST RESULTS\n" + test_table.round(3).to_string(),
    "\nBY AIRPORT\n" + by_airport.round(2).to_string(),
    "\nBY DAY TYPE\n" + by_day.round(2).to_string(),
    "\nLARGEST ERRORS\n" + worst.to_string(index=False),
    "\nIMPORTANCE\n" + importance.round(3).to_string()])
pd.set_option("display.width", 200)
print(text); open("forecast_results.txt", "w").write(text)
