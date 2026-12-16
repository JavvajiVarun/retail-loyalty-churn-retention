"""Download the Dunnhumby "The Complete Journey" data and convert it to Parquet.

Source: the `completejourney` R package (github.com/bradleyboehmke/completejourney),
which packages Dunnhumby's public retail loyalty-program dataset:
2,469 households, ~1.47M transactions, 52 weeks of 2017, plus campaigns,
coupon redemptions, products and demographics.
"""
from pathlib import Path
import urllib.request

import pandas as pd
import pyreadr

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
BASE_URL = "https://github.com/bradleyboehmke/completejourney/raw/master/data/"
FILES = {
    "transactions": "transactions.rds",
    "campaigns": "campaigns.rda",
    "campaign_descriptions": "campaign_descriptions.rda",
    "coupon_redemptions": "coupon_redemptions.rda",
    "demographics": "demographics.rda",
    "products": "products.rda",
}
# Weeks in this dataset run Monday-Sunday; week 1 starts 2016-12-26.
WEEK_ANCHOR = pd.Timestamp("2016-12-26")


def to_week(dates) -> pd.Series:
    dates = pd.to_datetime(pd.Series(dates))
    return ((dates - WEEK_ANCHOR).dt.days // 7 + 1).astype(int)


def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for fname in FILES.values():
        dest = RAW / fname
        if not dest.exists():
            print(f"downloading {fname}")
            urllib.request.urlretrieve(BASE_URL + fname, dest)


def load(name: str) -> pd.DataFrame:
    result = pyreadr.read_r(str(RAW / FILES[name]))
    df = next(iter(result.values()))
    # pyreadr gives categoricals / pandas string dtypes; plain types keep Parquet + DuckDB simple
    for col in df.columns:
        if isinstance(df[col].dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].astype(object).where(df[col].notna(), None)
    return df


def main() -> None:
    download()
    OUT.mkdir(parents=True, exist_ok=True)

    tx = load("transactions")
    tx["coupon_used"] = (tx["coupon_disc"] != 0).astype(int)
    tx.to_parquet(OUT / "transactions.parquet", index=False)

    desc = load("campaign_descriptions")
    desc["start_week"] = to_week(desc["start_date"]).values
    desc["end_week"] = to_week(desc["end_date"]).values
    desc["start_date"] = desc["start_date"].astype(str)
    desc["end_date"] = desc["end_date"].astype(str)
    desc.to_parquet(OUT / "campaign_descriptions.parquet", index=False)

    load("campaigns").to_parquet(OUT / "campaigns.parquet", index=False)

    red = load("coupon_redemptions")
    red["week"] = to_week(red["redemption_date"]).values
    red["redemption_date"] = red["redemption_date"].astype(str)
    red.to_parquet(OUT / "coupon_redemptions.parquet", index=False)

    load("demographics").to_parquet(OUT / "demographics.parquet", index=False)
    load("products").to_parquet(OUT / "products.parquet", index=False)

    print(f"transactions: {len(tx):,} rows, {tx['household_id'].nunique():,} households, "
          f"weeks {tx['week'].min()}-{tx['week'].max()}")


if __name__ == "__main__":
    main()
