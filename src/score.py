"""Score households with the saved models. Used locally (DuckDB) and by gcp/score_to_bigquery.py.

Local usage (scores the latest week, writes reports/member_scores.csv):
    python src/score.py --snapshot-week 52
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

import segment
from features import FEATURES, build_snapshot, encode_demographics
from targeting import ASSUMPTIONS, expected_value

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
LABEL_COLS = ["spend_next13", "baskets_next13", "churned"]  # meaningless for the latest week


def score(features_df: pd.DataFrame) -> pd.DataFrame:
    df = features_df.drop(columns=[c for c in LABEL_COLS if c in features_df], errors="ignore")
    if "has_demographics" not in df:
        df = encode_demographics(df)
    for c in FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)

    churn = joblib.load(MODELS / "churn_model.joblib")
    clv = joblib.load(MODELS / "clv_model.joblib")
    seg = joblib.load(MODELS / "segments.joblib")

    X, scale = df[FEATURES], df["spend_l13"].clip(lower=20).values
    out = df[["household_id", "snapshot_week", "spend_l13"]].copy()
    out["churn_probability"] = churn["model"].predict_proba(X)[:, 1]
    out["predicted_clv_13w"] = (clv["point"].predict(X) * scale).clip(min=0)
    out["clv_p10"] = (clv["quantiles"][0.1].predict(X) * scale).clip(min=0)
    out["clv_p90"] = (clv["quantiles"][0.9].predict(X) * scale).clip(min=0)
    out["segment"] = pd.Series(segment.assign(df, seg["scaler"], seg["kmeans"])).map(seg["names"]).values
    out["expected_net_value"] = expected_value(out, ASSUMPTIONS)
    out["recommend_offer"] = out["expected_net_value"] > 0
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot-week", type=int, default=52)
    args = ap.parse_args()
    scores = score(build_snapshot(args.snapshot_week))
    scores.to_csv(ROOT / "reports" / "member_scores.csv", index=False)
    print(f"scored {len(scores):,} households at week {args.snapshot_week}; "
          f"{int(scores['recommend_offer'].sum()):,} recommended for an offer")
    print(scores.groupby("segment")[["churn_probability", "predicted_clv_13w"]].mean().round(2))
