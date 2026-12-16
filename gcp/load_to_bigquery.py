"""Load the processed tables into BigQuery.

Usage:
    gcloud auth application-default login
    python gcp/load_to_bigquery.py --project YOUR_PROJECT --dataset retail_loyalty
"""
import argparse
from pathlib import Path

from google.cloud import bigquery

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
TABLES = ["transactions", "products", "campaigns", "campaign_descriptions",
          "coupon_redemptions", "demographics"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--dataset", default="retail_loyalty")
    ap.add_argument("--location", default="US")
    args = ap.parse_args()

    client = bigquery.Client(project=args.project)
    ds = bigquery.Dataset(f"{args.project}.{args.dataset}")
    ds.location = args.location
    client.create_dataset(ds, exists_ok=True)

    job_config = bigquery.LoadJobConfig(source_format=bigquery.SourceFormat.PARQUET,
                                        write_disposition="WRITE_TRUNCATE")
    for t in TABLES:
        table_id = f"{args.project}.{args.dataset}.{t}"
        with open(DATA / f"{t}.parquet", "rb") as f:
            client.load_table_from_file(f, table_id, job_config=job_config).result()
        print(f"loaded {table_id}: {client.get_table(table_id).num_rows:,} rows")


if __name__ == "__main__":
    main()
