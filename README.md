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
