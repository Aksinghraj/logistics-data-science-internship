# Logistics Data Science Analyst Internship

## Week 1: Data Collection and Cleaning Strategies in Logistics
Cleaning real, public data on 336,776 flights that departed New York City in 2013.

| File | Description |
|---|---|
| `1_collect_data.py` | Downloads, verifies and previews the raw data |
| `2_clean_data.py` | Cleans, validates and combines the data |
| `flights_clean.csv.gz` | Cleaned dataset (336,776 rows, 29 columns) |
| `flights_clean_sample.csv` | Random sample of 1,000 cleaned rows |
| `quality_report.txt` | Quality log, validation checks and outcomes |
| `Ankit_Singh_Logistics_Week1_Report.docx` | Report |

```bash
pip install -r requirements.txt
python 1_collect_data.py
python 2_clean_data.py
```

## Data source
nycflights13 (CC0), CSV copies from
[byuidatascience/data4python4ds](https://github.com/byuidatascience/data4python4ds).
Raw files are downloaded by the first script and are not stored here.

## Week 2: Exploratory Data Analysis and Visualization
| File | Description |
|---|---|
| `3_eda.py` | Analysis with pandas, Matplotlib and Seaborn |
| `eda_tables.xlsx`, `eda_summary.txt` | Summary tables and results |
| `eda_*.png` | Ten charts |
| `Ankit_Singh_Logistics_Week2_Report.docx` | Report |

Run (uses `flights_clean.csv.gz` from Week 1):
```bash
python 3_eda.py
```

![Late arrivals by hour](eda_2_hour.png)
