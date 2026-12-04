"""Merge and clean the three datasets into one CSV.

Sources (data/full_data):
  1. life_expectancy_data.csv  (Kaggle, WHO life expectancy)
  2. air_pollution.csv         (World Bank PM2.5, EN.ATM.PM25.MC.M3)
  3. urban_population.csv      (World Bank urban population %, SP.URB.TOTL.IN.ZS)

Output: data/clean_data/merged_data.csv  (one row per country-year)
Run from the repo root:  python code/data_transformation.py
"""
import re
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
FULL = ROOT / "data" / "full_data"
OUT = ROOT / "data" / "clean_data"

# Kaggle country name -> World Bank country name (after normalising)
ALIASES = {
    "bolivia (plurinational state of)": "bolivia",
    "cabo verde": "cabo verde",
    "turkey": "turkiye",
    "swaziland": "eswatini",
    "congo": "congo, rep.",
    "democratic republic of the congo": "congo, dem. rep.",
    "côte d'ivoire": "cote d'ivoire",
    "cote d'ivoire": "cote d'ivoire",
    "czechia": "czechia",
    "democratic people's republic of korea": "korea, dem. people's rep.",
    "republic of korea": "korea, rep.",
    "egypt": "egypt, arab rep.",
    "gambia": "gambia, the",
    "iran (islamic republic of)": "iran, islamic rep.",
    "kyrgyzstan": "kyrgyz republic",
    "lao people's democratic republic": "lao pdr",
    "micronesia (federated states of)": "micronesia, fed. sts.",
    "republic of moldova": "moldova",
    "saint kitts and nevis": "st. kitts and nevis",
    "saint lucia": "st. lucia",
    "saint vincent and the grenadines": "st. vincent and the grenadines",
    "slovakia": "slovak republic",
    "somalia": "somalia, fed. rep.",
    "the former yugoslav republic of macedonia": "north macedonia",
    "united kingdom of great britain and northern ireland": "united kingdom",
    "united republic of tanzania": "tanzania",
    "united states of america": "united states",
    "venezuela (bolivarian republic of)": "venezuela, rb",
    "viet nam": "viet nam",
    "yemen": "yemen, rep.",
    "bahamas": "bahamas, the",
    "brunei darussalam": "brunei darussalam",
}


def norm(s):
    return re.sub(r"\s+", " ", str(s).strip().lower())


def clean_columns(df):
    df = df.copy()
    df.columns = [re.sub(r"[^0-9a-z]+", "_", c.strip().lower()).strip("_")
                  for c in df.columns]
    return df


def load_wb(path, name):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df[["countryiso3code", "country.value", "date", "value"]]
    df.columns = ["iso3", "wb_country", "year", name]
    df["year"] = df["year"].astype(int)
    df["key"] = df["wb_country"].map(norm)
    return df


def main():
    le = clean_columns(pd.read_csv(FULL / "life_expectancy_data.csv"))
    le["country"] = le["country"].str.strip()
    le["key"] = le["country"].map(norm).replace(ALIASES)

    air = load_wb(FULL / "air_pollution.csv", "pm25_air_pollution")
    urb = load_wb(FULL / "urban_population.csv", "urban_population_pct")

    # World Bank mixes countries with aggregates (World, regions, income groups).
    # Keeping only names that match a country in the life expectancy file drops
    # all aggregates. Also drop rows with an empty ISO3 code.
    keys = set(le["key"])
    air = air[air["key"].isin(keys) & air["iso3"].notna() & (air["iso3"] != "")]
    urb = urb[urb["key"].isin(keys) & urb["iso3"].notna() & (urb["iso3"] != "")]

    wb = air.merge(urb[["iso3", "year", "urban_population_pct"]],
                   on=["iso3", "year"], how="outer")
    wb = wb.drop_duplicates(["iso3", "year"])
    names = pd.concat([air, urb])[["iso3", "key"]].drop_duplicates("iso3")
    wb = wb.drop(columns=["key", "wb_country"]).merge(names, on="iso3")

    merged = le.merge(wb, on=["key", "year"], how="left")
    merged = merged.drop(columns="key")
    merged = merged.drop_duplicates(["country", "year"])

    unmatched = sorted(merged.loc[merged["iso3"].isna(), "country"].unique())
    print("Countries without a World Bank match (no ISO3):", unmatched)

    # Fix obvious data problems before imputing.
    merged["status"] = merged["status"].str.strip()
    merged = merged.sort_values(["country", "year"]).reset_index(drop=True)
    merged["iso3"] = merged.groupby("country")["iso3"].transform(
        lambda s: s.ffill().bfill())

    # Rows with no target are useless for the analysis.
    merged = merged.dropna(subset=["life_expectancy"])

    # Missing values: report, then fill numeric gaps by linear interpolation
    # inside each country (time series), then the country median, then the
    # global median. Method 1 (drop) vs method 2 (this) can be compared later.
    num_cols = merged.select_dtypes("number").columns.drop("year")
    print("Missing values before:\n", merged[num_cols].isna().sum()[lambda s: s > 0])
    OUT.mkdir(parents=True, exist_ok=True)

    g = merged.groupby("country")
    for c in num_cols:
        merged[c] = g[c].transform(
            lambda s: s.interpolate(limit_direction="both"))
        merged[c] = g[c].transform(lambda s: s.fillna(s.median()))
        if c not in ("pm25_air_pollution", "urban_population_pct"):
            # World Bank has no data at all for a few tiny countries
            # (Cook Islands, Nauru, Niue): leave those NaN, do not invent them.
            merged[c] = merged[c].fillna(merged[c].median())
    print("Missing values after (except iso3 for unmatched):\n",
          merged.isna().sum()[lambda s: s > 0])

    merged.to_csv(OUT / "merged_data.csv", index=False)
    print("Saved", OUT / "merged_data.csv", merged.shape)


if __name__ == "__main__":
    main()
