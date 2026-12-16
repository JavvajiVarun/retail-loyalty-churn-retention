"""Run the full pipeline end to end (about 1 minute on a laptop)."""
import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

STEPS = ["prepare_data", "train_models", "campaign_impact", "targeting", "ab_test_design"]

if __name__ == "__main__":
    for step in STEPS:
        print(f"\n=== {step} ===")
        runpy.run_path(str(ROOT / "src" / f"{step}.py"), run_name="__main__")
    sys.argv = ["score.py", "--snapshot-week", "52"]
    print("\n=== score latest week ===")
    runpy.run_path(str(ROOT / "src" / "score.py"), run_name="__main__")

    merged = {}
    for name in ["models", "campaigns", "targeting", "ab_test"]:
        merged[name] = json.loads((ROOT / "reports" / f"metrics_{name}.json").read_text())
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(merged, indent=2))
    print("\nDone. Results in reports/metrics.json and reports/figures/")
