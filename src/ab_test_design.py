"""A/B test design for the retention offer.

The campaign analysis showed observational estimates are fragile, and the targeting
analysis depends on an assumed save rate. The fix is a randomized test:

  Population : households the model flags for an offer
  Randomize  : at household level, 50/50 treatment (offer) vs holdout (no offer)
  Primary    : 13-week churn rate (spend drops below 50% of prior 13 weeks)
  Secondary  : 13-week spend per household (revenue impact)
  Guardrails : discount cost per household, margin per household, unsubscribe/opt-out rate
  Variance reduction : CUPED, using pre-period (last 13 weeks) spend as the covariate

This script computes sample sizes from the real test-period numbers.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.power import NormalIndPower, TTestIndPower
from statsmodels.stats.proportion import proportion_effectsize

from plot_style import BLUE, GRAY, TEXT2, plt

ROOT = Path(__file__).resolve().parents[1]
REPORTS, FIGS = ROOT / "reports", ROOT / "reports" / "figures"
ALPHA, POWER = 0.05, 0.80


def n_per_arm_proportion(p0, p1):
    es = abs(proportion_effectsize(p0, p1))
    return int(np.ceil(NormalIndPower().solve_power(es, alpha=ALPHA, power=POWER, ratio=1)))


def n_per_arm_mean(delta, sd):
    return int(np.ceil(TTestIndPower().solve_power(delta / sd, alpha=ALPHA, power=POWER, ratio=1)))


def main():
    df = pd.read_csv(REPORTS / "test_scores.csv")
    # population a retention test would run on: the top 30% by predicted churn risk
    pop = df[df["churn_probability"] >= df["churn_probability"].quantile(0.70)]
    p0 = float(pop["churned"].mean())

    y, x = pop["spend_next13"].values, pop["spend_l13"].values
    sd_raw = float(y.std(ddof=1))
    theta = np.cov(y, x)[0, 1] / np.var(x, ddof=1)
    y_cuped = y - theta * (x - x.mean())
    sd_cuped = float(y_cuped.std(ddof=1))

    churn_rows = []
    for rel in [0.10, 0.15, 0.20, 0.25]:
        p1 = p0 * (1 - rel)
        churn_rows.append({"relative_reduction": rel, "churn_control": round(p0, 4), "churn_treatment": round(p1, 4),
                           "n_per_arm": n_per_arm_proportion(p0, p1)})
    spend_rows = []
    for delta in [10, 20, 30, 40]:
        spend_rows.append({"lift_usd_per_household_13w": delta,
                           "n_per_arm_raw": n_per_arm_mean(delta, sd_raw),
                           "n_per_arm_cuped": n_per_arm_mean(delta, sd_cuped)})

    results = {
        "alpha": ALPHA, "power": POWER,
        "test_population": "top 30% of active households by predicted churn risk",
        "population_size_in_this_dataset": int(len(pop)),
        "baseline_churn_rate": round(p0, 4),
        "spend_next13_sd": round(sd_raw, 2),
        "cuped_theta": round(float(theta), 4),
        "cuped_variance_reduction": round(1 - sd_cuped ** 2 / sd_raw ** 2, 4),
        "churn_metric": churn_rows,
        "spend_metric": spend_rows,
        "recommended_duration_weeks": 13,
        "notes": [
            "Randomize households, not stores, so the offer and holdout share the same stores and season.",
            "Fix the duration (13 weeks) up front; do not stop early when the result looks good (peeking inflates false positives).",
            "Check sample-ratio mismatch (50/50 split) before reading results.",
            "Report churn lift, spend lift, offer cost and net margin together; a lower churn rate that costs more than it saves is a loss.",
        ],
    }
    (REPORTS / "metrics_ab_test.json").write_text(json.dumps(results, indent=2))

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    d = [r["lift_usd_per_household_13w"] for r in spend_rows]
    ax.plot(d, [r["n_per_arm_raw"] for r in spend_rows], color=GRAY, marker="o", ms=6, label="Raw spend")
    ax.plot(d, [r["n_per_arm_cuped"] for r in spend_rows], color=BLUE, marker="o", ms=6, label="With CUPED")
    for r in spend_rows:
        ax.annotate(f"{r['n_per_arm_raw']:,}", (r["lift_usd_per_household_13w"], r["n_per_arm_raw"]),
                    xytext=(6, 6), textcoords="offset points", color=TEXT2, fontsize=8.5)
        ax.annotate(f"{r['n_per_arm_cuped']:,}", (r["lift_usd_per_household_13w"], r["n_per_arm_cuped"]),
                    xytext=(-8, -14), textcoords="offset points", ha="right", color=BLUE, fontsize=8.5)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.set_xlim(7, 44)
    ax.set(title="Households needed per arm to detect a spend lift", xlabel="Minimum detectable lift ($ per household, 13 weeks)",
           ylabel="Households per arm", xticks=d)
    ax.legend(loc="upper right")
    fig.savefig(FIGS / "ab_test_sample_size.png")
    plt.close(fig)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
