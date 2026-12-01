"""
Week 2: exploratory data analysis of flight operations.
Input : flights_clean.csv.gz (from Week 1)
Output: eda_*.png charts, eda_summary.txt, eda_tables.xlsx
Run   : python 3_eda.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ---------- 1. Load and prepare ----------
df = pd.read_csv("flights_clean.csv.gz", parse_dates=["sched_departure"], low_memory=False)
df["month"] = df["sched_departure"].dt.month
df["hour"] = df["sched_departure"].dt.hour
df["weekday"] = df["sched_departure"].dt.day_name().str[:3]
df["no_departure"] = df["flight_status"] == "No departure recorded"
done = df[df["flight_status"] == "Completed"].copy()     # delay measures need an arrival record
done["late"] = (done["arr_delay_min"] >= 15).astype(int)

# ---------- 2. Descriptive summary ----------
NUM = ["dep_delay_min", "arr_delay_min", "air_time_min", "distance_km"]
describe = done[NUM].describe(percentiles=[.25, .5, .75, .9, .95]).T
describe["skew"] = done[NUM].skew()

def performance(group):
    """Standard logistics performance measures for each group."""
    return done.groupby(group, observed=True).agg(
        Flights=("late", "size"), Late_pct=("late", "mean"),
        Mean_arr_delay=("arr_delay_min", "mean"), Median_arr_delay=("arr_delay_min", "median"),
        P90_arr_delay=("arr_delay_min", lambda s: s.quantile(.9))
    ).assign(Late_pct=lambda t: t["Late_pct"] * 100)

by_month, by_hour, by_origin = performance("month"), performance("hour"), performance("origin")
by_airline, by_dest = performance("airline_name"), performance("dest")
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
by_day = performance("weekday").reindex(days)
cancel_month = df.groupby("month")["no_departure"].mean() * 100

# Weather bands
done["visibility_band"] = pd.cut(done["visibility_km"], [-.1, 5, 10, 16, 17],
                                 labels=["0-5", "5-10", "10-16", "16+"])
done["rain"] = np.select([done["precip"] > 0, done["precip"] == 0], ["Precipitation", "Dry"], default=None)
by_vis, by_rain = performance("visibility_band"), performance("rain")

corr_cols = ["dep_delay_min", "arr_delay_min", "air_time_min", "distance_km", "hour",
             "temp_c", "humid", "wind_speed_kmh", "precip", "pressure", "visibility_km"]
corr = done[corr_cols].corr(method="spearman")
dep_arr_r = done["dep_delay_min"].corr(done["arr_delay_min"])
dist_air_r = done["distance_km"].corr(done["air_time_min"])

# Delay concentration: share of all late minutes caused by the worst 10% of flights
positive = done["arr_delay_min"].clip(lower=0).sort_values(ascending=False)
top10_share = positive.head(int(len(positive) * .10)).sum() / positive.sum() * 100

# How strongly does a late start lead to a late finish?
late_if_dep_late = done.loc[done["dep_delay_min"] >= 15, "late"].mean() * 100
late_if_dep_ontime = done.loc[done["dep_delay_min"] <= 0, "late"].mean() * 100

# ---------- 3. Visualizations ----------
BLUE, ORANGE = "#2a78d6", "#eb6834"
sns.set_theme(style="whitegrid", rc={"axes.spines.top": False, "axes.spines.right": False})
def save(fig, name):
    fig.tight_layout(); fig.savefig(name, dpi=170); plt.close(fig)

# 1 Histogram of arrival delay
fig, ax = plt.subplots(figsize=(8, 4))
sns.histplot(done.loc[done["arr_delay_min"].between(-60, 180), "arr_delay_min"],
             binwidth=5, binrange=(-60, 180), color=BLUE, ax=ax)
ax.axvline(15, color="black", linestyle="--", label="Late threshold (15 min)")
ax.set(title="Distribution of arrival delay (-60 to 180 minutes shown)",
       xlabel="Arrival delay (minutes)", ylabel="Flights"); ax.legend()
save(fig, "eda_1_delay_histogram.png")

# 2 Hour of day
fig, ax = plt.subplots(figsize=(8, 4))
h = by_hour[by_hour["Flights"] >= 100]
ax.plot(h.index, h["Late_pct"], marker="o", color=BLUE, linewidth=2)
ax.set(title="Late arrivals by scheduled departure hour", xlabel="Hour (local time)",
       ylabel="Flights arriving late (%)", ylim=(0, None)); ax.set_xticks(h.index)
save(fig, "eda_2_hour.png")

# 3 Month: two charts rather than two y-axes
fig, axes = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True)
axes[0].bar(by_month.index, by_month["Late_pct"], color=BLUE); axes[0].set(ylabel="Late arrivals (%)", title="Monthly performance")
axes[1].bar(cancel_month.index, cancel_month.values, color=ORANGE); axes[1].set(ylabel="No departure (%)", xlabel="Month")
axes[1].set_xticks(range(1, 13))
save(fig, "eda_3_month.png")

# 4 Heatmap weekday x hour
pivot = done[done["hour"].between(5, 23)].pivot_table(index="weekday", columns="hour", values="late", aggfunc="mean").reindex(days) * 100
fig, ax = plt.subplots(figsize=(9, 3.8))
sns.heatmap(pivot, cmap="Blues", ax=ax, cbar_kws={"label": "Late (%)"})
ax.set(title="Late arrivals by weekday and hour", xlabel="Scheduled departure hour", ylabel="")
save(fig, "eda_4_heatmap.png")

# 5 Box plot by airline
order = done.groupby("airline_name")["arr_delay_min"].median().sort_values(ascending=False).index
fig, ax = plt.subplots(figsize=(8, 5.4))
sns.boxplot(done, y="airline_name", x="arr_delay_min", order=order, color=BLUE, showfliers=False, ax=ax)
ax.axvline(0, color="black", linewidth=1)
ax.set(title="Arrival delay by airline (extreme points hidden)", xlabel="Arrival delay (minutes)", ylabel="")
save(fig, "eda_5_airline_box.png")

# 6 Scatter departure vs arrival delay
sample = done.sample(6000, random_state=42)
fig, ax = plt.subplots(figsize=(7, 4.6))
sns.scatterplot(sample, x="dep_delay_min", y="arr_delay_min", s=10, alpha=.35, color=BLUE, edgecolor=None, ax=ax)
ax.set(title="Departure delay and arrival delay (random sample of 6,000)",
       xlabel="Departure delay (minutes)", ylabel="Arrival delay (minutes)")
save(fig, "eda_6_dep_arr_scatter.png")

# 7 Scatter distance vs air time
fig, ax = plt.subplots(figsize=(7, 4.4))
sns.scatterplot(sample, x="distance_km", y="air_time_min", s=10, alpha=.35, color=BLUE, edgecolor=None, ax=ax)
ax.set(title="Distance and air time (random sample of 6,000)", xlabel="Distance (km)", ylabel="Air time (minutes)")
save(fig, "eda_7_distance_airtime.png")

# 8 Correlation heatmap
labels = ["Dep delay", "Arr delay", "Air time", "Distance", "Hour", "Temp", "Humidity", "Wind", "Precip", "Pressure", "Visibility"]
fig, ax = plt.subplots(figsize=(8, 6.2))
sns.heatmap(corr, vmin=-1, vmax=1, center=0, cmap="vlag", annot=True, fmt=".2f", annot_kws={"size": 8},
            xticklabels=labels, yticklabels=labels, ax=ax)
ax.set_title("Spearman correlation matrix")
save(fig, "eda_8_correlation.png")

# 9 Weather
fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
for ax, table, title, xlabel in [(axes[0], by_vis, "By visibility", "Visibility (km)"), (axes[1], by_rain, "By precipitation", "")]:
    ax.bar(table.index.astype(str), table["Late_pct"], color=BLUE)
    for i, v in enumerate(table["Late_pct"]): ax.text(i, v + .5, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set(title=title, xlabel=xlabel)
axes[0].set_ylabel("Late arrivals (%)")
save(fig, "eda_9_weather.png")

# 10 Busiest destinations
top = by_dest.nlargest(15, "Flights").sort_values("Late_pct")
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.barh(top.index, top["Late_pct"], color=BLUE)
for i, (v, n) in enumerate(zip(top["Late_pct"], top["Flights"])): ax.text(v + .3, i, f"{v:.1f}% (n={n:,})", va="center", fontsize=8)
ax.set(title="Late arrivals at the 15 busiest destinations", xlabel="Late arrivals (%)", xlim=(0, top["Late_pct"].max() * 1.25))
save(fig, "eda_10_destinations.png")

# ---------- 4. Export ----------
tables = {"Describe": describe, "Month": by_month, "Hour": by_hour, "Weekday": by_day, "Origin": by_origin,
          "Airline": by_airline, "Destination": by_dest, "Visibility": by_vis, "Precipitation": by_rain, "Correlation": corr}
with pd.ExcelWriter("eda_tables.xlsx") as xl:
    for name, t in tables.items():
        t.round(3).to_excel(xl, sheet_name=name)
pd.set_option("display.width", 200)
out = [f"All flights: {len(df):,}  Completed: {len(done):,}  Late: {done['late'].mean()*100:.2f}%"]
for name, t in tables.items():
    shown = t.sort_values("Flights", ascending=False).head(15) if name == "Destination" else t
    out.append(f"\n== {name} ==\n{shown.round(2).to_string()}")
out += ["\n== No departure % by month ==\n" + cancel_month.round(2).to_string(),
        f"\nPearson dep vs arr delay: {dep_arr_r:.3f}", f"Pearson distance vs air time: {dist_air_r:.3f}",
        f"Worst 10% of flights share of late minutes: {top10_share:.1f}%",
        f"Late arrival % when departure 15+ min late: {late_if_dep_late:.1f}",
        f"Late arrival % when departed on time or early: {late_if_dep_ontime:.1f}"]
text = "\n".join(out)
print(text)
open("eda_summary.txt", "w").write(text)
