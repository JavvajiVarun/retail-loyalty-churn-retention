"""Did the retailer's targeted ("Type A") campaigns actually lift spend?

Campaigns in this data were NOT randomized: the retailer chose who got them, and it
chose its better customers. A naive treated-vs-untreated comparison is therefore biased.

Method, per campaign:
  1. Population: households active in the 13 weeks before the campaign start.
  2. Propensity model: P(received campaign | pre-campaign behavior), using the same
     feature SQL at snapshot = start week - 1.
  3. 1:1 nearest-neighbor matching on the propensity logit (with replacement, caliper
     0.2 SD), so each targeted household is compared with a similar untargeted one.
  4. Difference-in-differences on weekly spend (campaign weeks minus the 8 weeks before)
     within the matched sample, which also removes any remaining stable gap.
  5. Bootstrap 95% confidence interval (resampling matched pairs).

(Inverse-propensity weighting was tried first. Overlap between targeted and untargeted
households is thin, so a few controls got huge weights and balance got worse, not better.
Matching gave much better balance.)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from features import FEATURES, build_snapshot, connect
from plot_style import BLUE, GRAY, ORANGE, TEXT2, plt

ROOT = Path(__file__).resolve().parents[1]
DATA, REPORTS, FIGS = ROOT / "data" / "processed", ROOT / "reports", ROOT / "reports" / "figures"
PRE_WEEKS = 8
PS_FEATURES = [f for f in FEATURES if f not in ("campaigns_26w", "type_a_campaigns_26w")]
SEED = 42


def weekly_spend(tx, households, start, end):
    w = tx[(tx["week"] >= start) & (tx["week"] <= end)]
    s = w.groupby("household_id")["sales_value"].sum().reindex(households, fill_value=0)
    return s / (end - start + 1)


def analyze_campaign(cid, start, end, tx, campaigns, con, rng):
    snap = build_snapshot(start - 1, con)  # active households + pre-campaign features
    hh = snap["household_id"].values
    treated_ids = set(campaigns.loc[campaigns["campaign_id"] == cid, "household_id"])
    t = snap["household_id"].isin(treated_ids).astype(int).values

    X = np.log1p(snap[PS_FEATURES].clip(lower=0))
    ps_model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=3000, C=10))
    ps = np.clip(ps_model.fit(X, t).predict_proba(X)[:, 1], 0.01, 0.99)
    logit = np.log(ps / (1 - ps))

    treated_idx, control_idx = np.where(t == 1)[0], np.where(t == 0)[0]
    nn = NearestNeighbors(n_neighbors=1).fit(logit[control_idx, None])
    dist, pos = nn.kneighbors(logit[treated_idx, None])
    keep = dist[:, 0] <= 0.2 * logit.std()
    mt, mc = treated_idx[keep], control_idx[pos[keep, 0]]

    pre = weekly_spend(tx, hh, start - PRE_WEEKS, start - 1).values
    during = weekly_spend(tx, hh, start, end).values
    diff = during - pre

    naive = during[t == 1].mean() - during[t == 0].mean()
    did = diff[t == 1].mean() - diff[t == 0].mean()
    matched_did = diff[mt].mean() - diff[mc].mean()

    boots = []
    for _ in range(1000):
        bt, bc = rng.integers(0, len(treated_idx), len(treated_idx)), rng.integers(0, len(control_idx), len(control_idx))
        tt, cc = treated_idx[bt], control_idx[bc]
        pairs = rng.integers(0, len(mt), len(mt))
        boots.append((during[tt].mean() - during[cc].mean(),
                      diff[tt].mean() - diff[cc].mean(),
                      diff[mt[pairs]].mean() - diff[mc[pairs]].mean()))
    lo, hi = np.percentile(np.array(boots), [2.5, 97.5], axis=0)
    point = (naive, did, matched_did)

    balance_vars = ["spend_l13", "baskets_l13", "recency_weeks", "distinct_departments", "has_demographics"]

    def smd(v, a, b):
        x = snap[v].fillna(0).values
        sd = np.sqrt((x[t == 1].var() + x[t == 0].var()) / 2) or 1.0
        return round(float((x[a].mean() - x[b].mean()) / sd), 3)

    balance = {v: {"before": smd(v, treated_idx, control_idx), "after_matching": smd(v, mt, mc)}
               for v in balance_vars}

    names = ["naive_difference", "did", "matched_did"]
    return {
        "campaign_id": cid, "weeks": [int(start), int(end)],
        "treated": int(t.sum()), "controls": int((t == 0).sum()),
        "treated_matched": int(keep.sum()), "unique_controls_used": int(len(set(mc))),
        "treated_pre_weekly_spend": round(float(pre[t == 1].mean()), 2),
        "control_pre_weekly_spend": round(float(pre[t == 0].mean()), 2),
        **{n: {"weekly_lift_per_household": round(float(point[i]), 2),
               "ci95": [round(float(lo[i]), 2), round(float(hi[i]), 2)]} for i, n in enumerate(names)},
        "matched_did_pct_of_pre_spend": round(float(matched_did / pre[mt].mean()), 4),
        "balance_smd": balance,
    }


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    tx = pd.read_parquet(DATA / "transactions.parquet", columns=["household_id", "week", "sales_value"])
    camps = pd.read_parquet(DATA / "campaigns.parquet")
    desc = pd.read_parquet(DATA / "campaign_descriptions.parquet")
    type_a = desc[(desc["campaign_type"] == "Type A") & (desc["start_week"] >= 14)]  # need some purchase history first
    con, rng = connect(), np.random.default_rng(SEED)

    results = [analyze_campaign(r.campaign_id, int(r.start_week), int(min(r.end_week, 52)), tx, camps, con, rng)
               for r in type_a.sort_values("start_week").itertuples()]
    (REPORTS / "metrics_campaigns.json").write_text(json.dumps(results, indent=2))

    fig, ax = plt.subplots(figsize=(7.5, 4))
    methods = [("naive_difference", "Naive (treated vs not)", GRAY),
               ("did", "Difference-in-differences", ORANGE),
               ("matched_did", "Propensity-matched DiD", BLUE)]
    x = np.arange(len(results))
    for j, (key, label, color) in enumerate(methods):
        vals = [r[key]["weekly_lift_per_household"] for r in results]
        errs = np.array([[v - r[key]["ci95"][0], r[key]["ci95"][1] - v] for v, r in zip(vals, results)]).T
        ax.bar(x + (j - 1) * 0.26, vals, width=0.24, color=color, label=label, yerr=errs,
               error_kw={"elinewidth": 1, "ecolor": TEXT2, "capsize": 2})
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks(x, [f"Campaign {r['campaign_id']}\n(weeks {r['weeks'][0]}-{r['weeks'][1]})" for r in results])
    ax.set(title="Estimated weekly spend lift per targeted household", ylabel="$ per household per week")
    ax.set_ylim(-5, 48)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8.5)
    ax.grid(axis="x", visible=False)
    fig.savefig(FIGS / "campaign_impact.png")
    plt.close(fig)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
