"""
Step 1: collect and preview public transportation data.
Data: nycflights13 (flights that departed New York City in 2013; CC0 licence),
      CSV copies from the GitHub repository byuidatascience/data4python4ds.
Run : python 1_collect_data.py
"""
import hashlib
from pathlib import Path
from urllib.request import urlretrieve
import pandas as pd

COMMIT = "2d30ef46c8392d1f27f7f03463ac6005138a89dc"   # fixed version, so results can be repeated
BASE = f"https://raw.githubusercontent.com/byuidatascience/data4python4ds/{COMMIT}/data-raw"
FILES = {   # table name: SHA-256 checksum of the expected file
    "flights":  "563db8f117faf6ffd76aa868099df37dfa78dc17b5ac6d3d9ea6476e051a0bc4",
    "weather":  "e70e506bdf32170c3f7d7c5914d77f268b3399f922d2860f09556eaac30fe73b",
    "airports": "36c290b69800422f36618f471a042b670b9329e8eb0686eff44f371a9761e148",
    "airlines": "162551bd3401a12d63db3d92b7e66af3017d2e40d55919d6a678489323c10609",
}
folder = Path("data_raw")
folder.mkdir(exist_ok=True)

for name, expected in FILES.items():
    path = folder / f"{name}.csv"
    if not path.exists():                         # download only once
        urlretrieve(f"{BASE}/{name}/{name}.csv", path)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual == expected, f"{path} differs from the expected file"

    df = pd.read_csv(path)                        # preview
    print(f"\n===== {name.upper()}: {df.shape[0]:,} rows x {df.shape[1]} columns =====")
    print(df.head(3).to_string())
    print("\nData types:\n" + df.dtypes.to_string())
    missing = df.isna().sum()
    print("\nMissing values:\n" + (missing[missing > 0].to_string() if missing.any() else "none"))
    print("Duplicate rows:", df.duplicated().sum())
