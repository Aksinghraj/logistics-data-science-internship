"""
Step 2: clean, validate and combine the data.
Input : data_raw/*.csv (never modified)
Output: flights_clean.csv.gz, flights_clean_sample.csv, quality_report.txt
Run   : python 2_clean_data.py
"""
import numpy as np
import pandas as pd

raw = {n: pd.read_csv(f"data_raw/{n}.csv") for n in ["flights", "weather", "airports", "airlines"]}
flights, weather, airports, airlines = (raw[n].copy() for n in raw)
log = []
def note(issue, count):
    log.append(f"{issue}: {int(count):,}")

# ---------- A. Standardise text and remove duplicates ----------
def standardise_codes(df, columns, table):
    for col in columns:
        new = df[col].str.strip().str.upper()
        note(f"{table}.{col} codes needing correction", (df[col].notna() & (df[col] != new)).sum())
        df[col] = new

standardise_codes(flights, ["carrier", "tailnum", "origin", "dest"], "flights")
standardise_codes(weather, ["origin"], "weather")

KEY = ["carrier", "flight", "origin", "year", "month", "day", "sched_dep_time"]
note("Exact duplicate flight rows", flights.duplicated().sum())
note("Duplicate flights by business key", flights.duplicated(KEY).sum())
flights = flights.drop_duplicates().drop_duplicates(KEY)

# ---------- B. Normalise dates and times ----------
# Times are stored as numbers such as 517 (05:17). 2400 means midnight.
def to_minutes(hhmm):
    hours, minutes = hhmm // 100, hhmm % 100
    assert ((hours.dropna().between(0, 24)) & (minutes.dropna() < 60)).all(), "Invalid clock time"
    return hours * 60 + minutes

date = pd.to_datetime(flights[["year", "month", "day"]])
sched_min = to_minutes(flights["sched_dep_time"])
actual_min = to_minutes(flights["dep_time"])
note("Departure time recorded as 2400", (flights["dep_time"] == 2400).sum())
note("Arrival time recorded as 2400", (flights["arr_time"] == 2400).sum())

# Consistency: actual - scheduled should equal the delay (allowing for midnight)
gap = (actual_min - sched_min - flights["dep_delay"]) % 1440
note("Departure time and delay disagree", (gap.notna() & (gap != 0)).sum())

flights["sched_departure"] = date + pd.to_timedelta(sched_min, unit="min")
# Adding the delay gives the correct date even when a flight leaves after midnight
flights["actual_departure"] = flights["sched_departure"] + pd.to_timedelta(flights["dep_delay"], unit="min")
note("Departures that moved to a different date",
     (flights["actual_departure"].notna() &
      (flights["actual_departure"].dt.date != flights["sched_departure"].dt.date)).sum())
for col in ["arr_time", "sched_arr_time"]:      # destination local time, kept as HH:MM text
    m = to_minutes(flights[col]) % 1440
    flights[col.replace("time", "clock")] = m.map(
        lambda v: None if pd.isna(v) else f"{int(v)//60:02d}:{int(v)%60:02d}")

# ---------- C. Missing values: explain them, do not invent them ----------
flights["flight_status"] = np.select(
    [flights["dep_time"].isna(), flights["arr_delay"].isna()],
    ["No departure recorded", "Departed, no arrival delay recorded"], default="Completed")
for status, count in flights["flight_status"].value_counts().items():
    note(f"Status '{status}'", count)
note("Missing tail number set to UNKNOWN", flights["tailnum"].isna().sum())
flights["tailnum"] = flights["tailnum"].fillna("UNKNOWN")
# Arriving 15 or more minutes late counts as delayed; blank when there is no record
flights["arrived_late"] = (flights["arr_delay"] >= 15).astype("boolean").mask(flights["arr_delay"].isna())

# ---------- D. Outliers and plausibility ----------
flights["extreme_delay_flag"] = flights["dep_delay"] > 180
note("Departure delays over 3 hours (kept and flagged)", flights["extreme_delay_flag"].sum())
speed = flights["distance"] / flights["air_time"] * 60      # miles per hour
flights["speed_check_flag"] = speed.notna() & ~speed.between(100, 700)
note("Implausible average speed (outside 100-700 mph)", flights["speed_check_flag"].sum())

bad_wind = weather["wind_speed"] > 100
note("Weather: impossible wind speed set to blank", bad_wind.sum())
weather.loc[bad_wind, "wind_speed"] = np.nan

local_key = ["origin", "year", "month", "day", "hour"]
note("Weather: repeated local hour (clocks moved back)", weather.duplicated(local_key).sum())
weather["time_hour"] = pd.to_datetime(weather["time_hour"], utc=True)
assert not weather.duplicated(["origin", "time_hour"]).any()   # UTC time is a safe key

# Fill only very short gaps (up to 3 readings) in slowly changing measures
weather = weather.sort_values(["origin", "time_hour"]).reset_index(drop=True)
for col in ["temp", "humid", "wind_speed", "pressure"]:
    before = weather[col].isna()
    gap_id = (~before).groupby(weather["origin"]).cumsum()
    gap_size = before.groupby([weather["origin"], gap_id]).transform("sum")
    estimate = weather.groupby("origin")[col].transform(lambda s: s.interpolate(limit_area="inside"))
    use = before & (gap_size <= 3) & estimate.notna()
    weather.loc[use, col] = estimate[use]
    weather[f"{col}_filled_flag"] = use
    note(f"Weather {col}: missing / filled from neighbouring readings", before.sum())
    log[-1] += f" / {int(use.sum()):,}"
note("Weather wind_gust blank (left blank)", weather["wind_gust"].isna().sum())

# ---------- E. Normalise units ----------
flights["distance_km"] = (flights["distance"] * 1.609344).round(1)
weather["temp_c"] = ((weather["temp"] - 32) * 5 / 9).round(2)
weather["wind_speed_kmh"] = (weather["wind_speed"] * 1.609344).round(2)
weather["visibility_km"] = (weather["visib"] * 1.609344).round(2)

# ---------- F. Combine tables ----------
flights["time_hour"] = pd.to_datetime(flights["time_hour"], utc=True)
w_cols = ["origin", "time_hour", "temp_c", "humid", "wind_speed_kmh", "precip", "pressure",
          "visibility_km", "temp_filled_flag", "pressure_filled_flag"]
rows = len(flights)
df = (flights
      .merge(airlines.rename(columns={"name": "airline_name"}), on="carrier", how="left", validate="many_to_one")
      .merge(airports[["faa", "name"]].rename(columns={"faa": "dest", "name": "dest_airport_name"}),
             on="dest", how="left", validate="many_to_one")
      .merge(weather[w_cols], on=["origin", "time_hour"], how="left", validate="many_to_one",
             indicator="weather_match"))
df["weather_available"] = df.pop("weather_match") == "both"
assert len(df) == rows, "A join changed the number of flights"
unknown = df["dest_airport_name"].isna()
note("Flights whose destination is absent from the airport table", unknown.sum())
log.append("  codes: " + ", ".join(sorted(df.loc[unknown, "dest"].unique())))
df["dest_airport_name"] = df["dest_airport_name"].fillna("UNKNOWN")
note("Flights without matching weather", (~df["weather_available"]).sum())

df = df.drop(columns=["year", "month", "day", "hour", "minute", "dep_time", "sched_dep_time",
                      "arr_time", "sched_arr_time", "distance"])
df = df.rename(columns={"dep_delay": "dep_delay_min", "arr_delay": "arr_delay_min",
                        "air_time": "air_time_min", "time_hour": "sched_hour_utc"})
df = df.sort_values(["sched_departure", "origin", "carrier", "flight"]).reset_index(drop=True)

# ---------- G. Validate ----------
checks = {
    "Flight key is unique": not df.duplicated(["carrier", "flight", "origin", "sched_departure"]).any(),
    "Origins are EWR, JFK, LGA": set(df["origin"]) == {"EWR", "JFK", "LGA"},
    "All scheduled departures are in 2013": df["sched_departure"].dt.year.eq(2013).all(),
    "Distances are positive": (df["distance_km"] > 0).all(),
    "Completed flights have delay and air time":
        df.loc[df.flight_status == "Completed", ["arr_delay_min", "air_time_min"]].notna().all().all(),
    "Every airline code has a name": df["airline_name"].notna().all(),
    "Wind speed is plausible": not (df["wind_speed_kmh"] > 161).any(),
}
assert all(checks.values()), checks

# ---------- H. Outcomes ----------
done = df[df.flight_status == "Completed"]
by_airline = done.groupby("airline_name").agg(
    Flights=("flight", "size"), Late_pct=("arrived_late", "mean"), Median_arr_delay=("arr_delay_min", "median"))
by_airline["Late_pct"] = (by_airline["Late_pct"].astype(float) * 100).round(1)
by_origin = df.groupby("origin").agg(
    Scheduled=("flight", "size"), No_departure=("dep_delay_min", lambda s: s.isna().sum()),
    Mean_dep_delay=("dep_delay_min", "mean")).round(2)
no_dep = df[df.flight_status == "No departure recorded"].groupby(df["sched_departure"].dt.date).size()

lines = ["RAW SHAPES"] + [f"{n}: {t.shape}" for n, t in raw.items()]
lines += [f"\nCLEAN SHAPE: {df.shape}", "\nQUALITY LOG"] + log
lines += ["\nVALIDATION"] + [f"PASS - {name}" for name in checks]
lines += ["\nON-TIME OUTCOMES (completed flights)",
          f"Completed: {len(done):,}   Arrived 15+ min late: {done.arrived_late.astype(float).mean()*100:.2f}%",
          f"Median arrival delay: {done.arr_delay_min.median()} min   Mean: {done.arr_delay_min.mean():.2f} min",
          "\nBY AIRLINE\n" + by_airline.sort_values("Late_pct", ascending=False).to_string(),
          "\nBY ORIGIN\n" + by_origin.to_string(),
          "\nDAYS WITH MOST FLIGHTS WITHOUT A DEPARTURE\n" + no_dep.nlargest(5).to_string()]
text = "\n".join(lines)
print(text)
open("quality_report.txt", "w", encoding="utf-8").write(text)
df.to_csv("flights_clean.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
df.sample(1000, random_state=42).sort_values("sched_departure").to_csv("flights_clean_sample.csv", index=False)
print("\nSaved flights_clean.csv.gz, flights_clean_sample.csv, quality_report.txt")
