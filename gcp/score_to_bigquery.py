"""Batch-score current members in BigQuery and write the scores back to a table.

1. Runs sql/features.sql inside BigQuery (same SQL as the local DuckDB pipeline).
2. Scores every active household with the saved churn, CLV and segment models.
3. Writes `member_scores` (one row per household) for dashboards and campaign tools.

Run it on a schedule (Cloud Scheduler + Cloud Run job, or Vertex AI Pipelines) to
refresh scores weekly.

Usage:
    python gcp/score_to_bigquery.py --project YOUR_PROJECT --dataset retail_loyalty --snapshot-week 52
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from google.cloud import bigquery

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from score import score  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--dataset", default="retail_loyalty")
    ap.add_argument("--snapshot-week", type=int, default=52)
    args = ap.parse_args()

    client = bigquery.Client(project=args.project)
    sql = (ROOT / "sql" / "features.sql").read_text().format(
        snapshot_week=args.snapshot_week, ds=f"`{args.project}.{args.dataset}`.")
    out = score(client.query(sql).to_dataframe())
    out["scored_at"] = pd.Timestamp.now(tz="UTC")

    table_id = f"{args.project}.{args.dataset}.member_scores"
    client.load_table_from_dataframe(
        out, table_id, job_config=bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE")).result()
    print(f"wrote {len(out):,} scored households to {table_id}; "
          f"{int(out['recommend_offer'].sum()):,} recommended for an offer")


if __name__ == "__main__":
    main()
