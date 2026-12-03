import json
import requests
import pandas as pd
from pathlib import Path
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

RAW = Path("data/raw_data")
RAW.mkdir(parents=True, exist_ok=True)
PROCESSED = Path("data/full_data")
PROCESSED.mkdir(parents=True, exist_ok=True)
session = requests.Session()

retry_strategy = Retry(
    total=4,
    backoff_factor=2,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"],
)

adapter = HTTPAdapter(max_retries=retry_strategy)
session.mount("https://", adapter)


def fetch_data(code, start=2000, end=2015):
    path = RAW / f"{code}.json"
    if path.exists():
        print(f"{path.name} already exists.")
        return path
    url = f"https://api.worldbank.org/v2/country/all/indicator/{code}"
    params = {"date": f"{start}:{end}", "format": "json", "per_page": 20000}
    try:
        result = session.get(url, params=params, timeout=(15, 120))
        result.raise_for_status()
        response_data = result.json()
        if not isinstance(response_data, list) or len(response_data) < 2:
            raise ValueError("Invalid World Bank API response.")
        path.write_text(
            json.dumps(response_data, ensure_ascii=False, indent=4), encoding="utf-8"
        )
        print(f"Data saved to {path}")
        return path
    except requests.exceptions.RequestException as e:
        print(f"Request failed: {e}")
        return None


def json_to_csv(json_path, file_name):
    if json_path is None:
        return None
    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    records = data[1]
    if not records:
        print(f"No records found in {json_path.name}")
        return None
    df = pd.json_normalize(records)
    csv_path = PROCESSED / f"{file_name}.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"Data saved to {csv_path}")
    return csv_path


pm25_json = fetch_data(code="EN.ATM.PM25.MC.M3", start=2000, end=2015)
pm25_csv = json_to_csv(pm25_json, "air_pollution")
urban_json = fetch_data(code="SP.URB.TOTL.IN.ZS", start=2000, end=2015)
urban_csv = json_to_csv(urban_json, "urban_population")
if pm25_csv and urban_csv:
    pm25_df = pd.read_csv(pm25_csv)
    urban_df = pd.read_csv(urban_csv)
    print("\nPM2.5 Data:")
    print(pm25_df.head())
    print("\nUrban Population Data:")
    print(urban_df.head())
    print("\nData Extraction Completed Successfully!")
else:
    print("\nData Extraction Failed. Please check the connection.")
