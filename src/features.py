"""Build household feature snapshots by running sql/features.sql on DuckDB.

The same SQL file runs on BigQuery (see gcp/score_to_bigquery.py); only the
table prefix changes.
"""
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
SQL = (ROOT / "sql" / "features.sql").read_text()
TABLES = ["transactions", "products", "campaigns", "campaign_descriptions",
          "coupon_redemptions", "demographics"]

# Out-of-time design: train on the snapshot at week 26 (label = weeks 27-39),
# test on the snapshot at week 39 (label = weeks 40-52). Week 53 is a partial week.
TRAIN_SNAPSHOT = 26
TEST_SNAPSHOT = 39

AGE_ORDER = ["19-24", "25-34", "35-44", "45-54", "55-64", "65+"]
INCOME_ORDER = ["Under 15K", "15-24K", "25-34K", "35-49K", "50-74K", "75-99K",
                "100-124K", "125-149K", "150-174K", "175-199K", "200-249K", "250K+"]

FEATURES = [
    "recency_weeks", "weeks_since_first_26w", "baskets_26w", "baskets_l13", "baskets_p13",
    "baskets_l4", "spend_26w", "spend_l13", "spend_p13", "spend_l4", "active_weeks_26w",
    "active_weeks_l8", "distinct_products", "distinct_departments", "distinct_stores",
    "avg_basket_value", "spend_trend_l13_vs_p13", "basket_trend_l13_vs_p13",
    "spend_trend_l4_vs_l13", "private_label_share", "discount_share", "coupon_basket_share",
    "campaigns_26w", "type_a_campaigns_26w", "coupon_redemptions_26w",
    "has_demographics",
]
# Demographic detail (age, income, household size...) exists for only ~1/3 of households.
# Whether a household shared it at all ("has_demographics") is a strong engagement signal;
# the detailed bands added nothing on out-of-time test, so they are kept for analysis only.
DEMOGRAPHIC_DETAIL = ["age_band", "income_band", "household_size_num", "has_kids", "is_homeowner"]


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    for t in TABLES:
        con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet('{DATA / (t + '.parquet')}')")
    return con


def encode_demographics(df: pd.DataFrame) -> pd.DataFrame:
    """Turn demographic strings into ordered numbers. Only ~1/3 of households have
    demographics, so missing stays NaN (LightGBM handles it) plus a flag."""
    df = df.copy()
    df["has_demographics"] = df["age"].notna().astype(int)
    df["age_band"] = df["age"].map({v: i for i, v in enumerate(AGE_ORDER)})
    df["income_band"] = df["income"].map({v: i for i, v in enumerate(INCOME_ORDER)})
    df["household_size_num"] = df["household_size"].map({"1": 1, "2": 2, "3": 3, "4": 4, "5+": 5})
    df["has_kids"] = df["kids_count"].map({"0": 0, "1": 1, "2": 1, "3+": 1})
    df["is_homeowner"] = df["home_ownership"].map(
        {"Homeowner": 1, "Probable Homeowner": 1, "Renter": 0, "Probable Renter": 0})
    return df


def build_snapshot(snapshot_week: int, con=None) -> pd.DataFrame:
    con = con or connect()
    df = con.execute(SQL.format(snapshot_week=snapshot_week, ds="")).df()
    df = encode_demographics(df)
    for c in FEATURES + DEMOGRAPHIC_DETAIL:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    df["spend_next13"] = df["spend_next13"].astype(float)
    df["churned"] = df["churned"].astype(int)
    return df


def load_train_test():
    con = connect()
    return build_snapshot(TRAIN_SNAPSHOT, con), build_snapshot(TEST_SNAPSHOT, con)


if __name__ == "__main__":
    train, test = load_train_test()
    for name, d in [("train", train), ("test", test)]:
        print(f"{name}: {len(d):,} active households, churn rate {d['churned'].mean():.1%}, "
              f"mean next-13w spend ${d['spend_next13'].mean():,.0f}")
    print(train[FEATURES].describe().T[["mean", "min", "max"]].round(2))
