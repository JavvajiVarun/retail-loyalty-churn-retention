"""Who should get a retention offer?

Rank households by expected net value of an offer and compare that with simpler rules,
scored against what actually happened in the out-of-time test period.

Expected net value of an offer to household i:
    P(churn_i) * SAVE_RATE * MARGIN * value_at_risk_i  -  OFFER_COST
where value_at_risk_i = predicted spend that would be lost if they lapse
(last-13-week spend minus the CLV model's 10th-percentile spend, floored at 0).

SAVE_RATE, MARGIN and OFFER_COST are business ASSUMPTIONS, stated up front and varied in
a sensitivity table. In practice SAVE_RATE comes from an A/B test (see ab_test_design.py).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from plot_style import AQUA, BLUE, GRAY, ORANGE, TEXT2, plt

ROOT = Path(__file__).resolve().parents[1]
REPORTS, FIGS = ROOT / "reports", ROOT / "reports" / "figures"
ASSUMPTIONS = {"save_rate": 0.20, "gross_margin": 0.30, "offer_cost_usd": 5.0}


def realized_value(df, targeted, a):
    """Net value actually realized on the test period if `targeted` households got the offer."""
    lost = (df["spend_l13"] - df["spend_next13"]).clip(lower=0)
    saved = df["churned"] * a["save_rate"] * a["gross_margin"] * lost
    return float((saved - a["offer_cost_usd"])[targeted].sum())


def expected_value(df, a):
    at_risk = (df["spend_l13"] - df["clv_p10"]).clip(lower=0)
    return df["churn_probability"] * a["save_rate"] * a["gross_margin"] * at_risk - a["offer_cost_usd"]


def curve(df, score, a, fractions):
    order = np.argsort(-score.values)
    out = []
    for f in fractions:
        k = int(round(f * len(df)))
        mask = np.zeros(len(df), bool)
        mask[order[:k]] = True
        out.append(realized_value(df, mask, a))
    return out


def main():
    df = pd.read_csv(REPORTS / "test_scores.csv")
    a = ASSUMPTIONS
    df["expected_net_value"] = expected_value(df, a)
    rng = np.random.default_rng(42)
    strategies = {
        "Model: expected net value": df["expected_net_value"],
        "Model: churn probability only": df["churn_probability"],
        "Rule: highest past spend": df["spend_l13"],
        "Random": pd.Series(rng.random(len(df))),
    }
    fractions = np.linspace(0, 1, 41)
    curves = {k: curve(df, s, a, fractions) for k, s in strategies.items()}

    ev_targets = df["expected_net_value"] > 0
    results = {
        "assumptions": a,
        "households_scored": int(len(df)),
        "ev_policy": {
            "households_targeted": int(ev_targets.sum()),
            "share_targeted": round(float(ev_targets.mean()), 4),
            "realized_net_value_usd": round(realized_value(df, ev_targets.values, a), 0),
            "churners_reached": int(df.loc[ev_targets, "churned"].sum()),
            "churners_total": int(df["churned"].sum()),
        },
        "same_budget_comparison_usd": {},
        "best_value_by_strategy": {k: {"net_value_usd": round(max(v), 0),
                                       "share_targeted": round(float(fractions[int(np.argmax(v))]), 3)}
                                   for k, v in curves.items()},
        "target_everyone_usd": round(curves["Random"][-1], 0),
    }
    k = ev_targets.sum()
    for name, s in strategies.items():
        mask = np.zeros(len(df), bool)
        mask[np.argsort(-s.values)[:k]] = True
        results["same_budget_comparison_usd"][name] = round(realized_value(df, mask, a), 0)

    # sensitivity: does the ranking still beat the rules if the assumptions change?
    sens = []
    for save_rate in [0.1, 0.2, 0.3]:
        for cost in [2.5, 5.0, 10.0]:
            aa = {**a, "save_rate": save_rate, "offer_cost_usd": cost}
            ev = expected_value(df, aa)
            sens.append({"save_rate": save_rate, "offer_cost_usd": cost,
                         "share_targeted": round(float((ev > 0).mean()), 3),
                         "model_net_value_usd": round(realized_value(df, (ev > 0).values, aa), 0),
                         "target_everyone_usd": round(realized_value(df, np.ones(len(df), bool), aa), 0)})
    results["sensitivity"] = sens
    (REPORTS / "metrics_targeting.json").write_text(json.dumps(results, indent=2))

    fig, ax = plt.subplots(figsize=(7, 4))
    colors = [BLUE, AQUA, ORANGE, GRAY]
    for (name, vals), c in zip(curves.items(), colors):
        ax.plot(fractions * 100, vals, color=c, label=name, lw=2 if c != GRAY else 1.5)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.axvline(results["ev_policy"]["share_targeted"] * 100, color=BLUE, lw=1, ls=":")
    ax.annotate("model's cut-off: offer only where\nexpected net value > 0",
                xy=(results["ev_policy"]["share_targeted"] * 100, results["ev_policy"]["realized_net_value_usd"]),
                xytext=(45, results["ev_policy"]["realized_net_value_usd"] * 0.6), color=TEXT2, fontsize=8.5,
                arrowprops={"arrowstyle": "-", "color": TEXT2, "lw": 0.8})
    ax.set(title="Net value of a retention offer vs share of members targeted (test period)",
           xlabel="% of active households targeted", ylabel="Realized net value ($)")
    ax.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
    ax.legend(loc="lower left", fontsize=8.5)
    fig.savefig(FIGS / "targeting_value_curve.png")
    plt.close(fig)
    df.to_csv(REPORTS / "test_scores.csv", index=False)
    print(json.dumps({k: v for k, v in results.items() if k != "sensitivity"}, indent=2))


if __name__ == "__main__":
    main()
