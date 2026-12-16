# Customer Churn Prediction & Retention Targeting for Retail Loyalty Programs

An end-to-end data science project on **real retail loyalty-program data**: predict which members are about to lapse, estimate how much they are worth, check whether past marketing campaigns actually worked, decide who should get a retention offer, and design the A/B test that would prove it.

**Data:** Dunnhumby *The Complete Journey*: 2,469 loyalty households, 1.47M transactions over 52 weeks, 27 marketing campaigns, coupon redemptions, products and demographics (via the [`completejourney`](https://github.com/bradleyboehmke/completejourney) package).

**Stack:** Python (pandas, scikit-learn, LightGBM, statsmodels) · SQL (DuckDB locally, **BigQuery** on GCP) · matplotlib

---

## Results at a glance

| Question | Answer |
|---|---|
| Can we predict who will lapse? | **Yes, moderately.** Out-of-time ROC-AUC **0.707** (PR-AUC 0.337 vs an 18% base rate). The top 10% riskiest households churn at **39%**, **2.2×** the average. |
| What predicts churn? | A household's spend *slowing in the last 4 weeks*, longer time since last visit, fewer active weeks, and **not having shared demographic info** (8% vs 23% churn, a proxy for engagement). |
| What will each member spend? | The CLV model beats the "same as last quarter" baseline: RMSE **$262 vs $282** (−7%), and it halves the quantile loss at the 10th and 90th percentiles. |
| Did the retailer's targeted campaigns work? | A naive comparison says **+$34–37/week** per household. After propensity matching + difference-in-differences it's **+$1–4/week** (about 7% for two of three campaigns). **~90% of the naive "lift" was selection bias.** |
| Who should get a retention offer? | Ranking by **expected net value** (churn risk × value at risk × save rate − cost) earns **+$1,003** on the test period, while offering to everyone **loses $5,697** and ranking by churn risk alone **loses $363**. |
| How do we prove it? | A household-level A/B test on the top 30% by risk. Detecting a 20% relative churn reduction needs **743 households per arm**, and CUPED cuts the variance of the spend metric by **23%**. |

---

## Problem setup

**Snapshot design (no leakage).** Each model sees only the 26 weeks before a snapshot week and predicts the next 13 weeks.

| | Features from | Label from |
|---|---|---|
| Train snapshot | weeks 1–26 | weeks 27–39 |
| Test snapshot (out of time) | weeks 14–39 | weeks 40–52 |

Every reported metric is on the **later, unseen** test period, the way a model would be used in production.

**Population:** households with any purchase in the last 13 weeks (≈2,300 per snapshot).

**Churn label:** in a grocery loyalty program, customers rarely "cancel"; they quietly shift spend elsewhere. So churn = **next-13-week spend falls below 50% of last-13-week spend** (18–20% of households).

**CLV target:** dollars spent in the next 13 weeks.

## Pipeline

```
data/raw (Complete Journey)
   │  src/prepare_data.py      download + convert to Parquet, add week numbers
   ▼
sql/features.sql               30 household features, one SQL file for DuckDB *and* BigQuery
   │  src/features.py          builds train / test snapshots
   ▼
src/train_models.py            K-Means segments · churn (LogReg vs LightGBM) · CLV (point + quantiles)
src/campaign_impact.py         propensity matching + difference-in-differences on real campaigns
src/targeting.py               expected-value targeting vs simple rules
src/ab_test_design.py          power analysis + CUPED for the retention-offer test
src/score.py                   score the latest week  →  gcp/score_to_bigquery.py writes member_scores
```

## 1. Features (`sql/features.sql`)

Recency, frequency and spend over 4, 13 and 26 weeks; **trends** (last 13 vs prior 13 weeks, last 4 vs last 13); basket value; category breadth; store count; private-label share; discount and coupon behavior; campaigns received; and whether demographics are on file. The same SQL file runs locally on DuckDB and on BigQuery. Only the table prefix changes.

## 2. Customer segments (K-Means)

| Segment | Households | Median 26-week spend | Churn rate | Share of next-quarter revenue |
|---|---|---|---|---|
| Loyal high-value | 996 | $1,511 | 11% | 75% |
| Regular mid-value | 843 | $410 | 19% | 19% |
| New / ramping up | 151 | $259 | 28% | 3% |
| Light / lapsing | 326 | $90 | 33% | 3% |

k = 4 was chosen for business interpretability. Silhouette scores are modest at every k (0.16–0.20), which is normal for continuous spending behavior, so the segments are a summary rather than sharply separated groups.

![segments](reports/figures/segments_churn.png)

## 3. Churn model

| Model (out-of-time test) | ROC-AUC | PR-AUC |
|---|---|---|
| Rule: weeks since last visit | 0.628 | – |
| Logistic regression | 0.697 | 0.320 |
| **LightGBM** (tuned with 5-fold CV on the train snapshot) | **0.707** | **0.337** |

- **Lift:** top decile churns at 39% (2.2× the 18% average); the top 20% of scores captures 38% of all churners.
- **Calibration:** Brier score 0.137 vs 0.149 for predicting the base rate. Isotonic re-calibration was tested and made it slightly *worse* (0.138), so the raw probabilities are used.
- **Honest read:** AUC ≈ 0.70 is typical for predicting behavior in non-contract retail. The value comes from *ranking* (decile lift) and from combining risk with value (section 5), not from a perfect classifier.

![roc](reports/figures/churn_roc_pr.png)
![lift](reports/figures/churn_lift_by_decile.png)

**Drivers (TreeSHAP):** has demographics on file → lower risk; a spend spike vs the prior quarter → *higher* risk (spikes tend to fall back, so the next quarter is more likely to drop 50%); a slowdown in the last 4 weeks → higher risk; more weeks since last visit → higher risk; more active weeks → lower risk.

![shap](reports/figures/churn_shap_importance.png)

## 4. Customer lifetime value (next 13 weeks)

Fitting dollars directly did no better than the naive baseline (spend is heavily skewed). Predicting the **growth ratio** (next ÷ last 13-week spend, weighted by spend) did:

| | RMSE | MAE | Quantile loss p10 | p50 | p90 |
|---|---|---|---|---|---|
| Naive: "same as last 13 weeks" | $282 | $186 | 87.8 | 92.8 | 97.7 |
| **LightGBM** | **$262** | **$176** | **34.5** | **88.0** | **51.0** |

The p10–p90 interval covers 72% of households (target 80%), so the intervals are a little too narrow. Conformal calibration would be the next step.

![clv](reports/figures/clv_pred_vs_actual.png)

## 5. Did past campaigns work? (causal inference)

The retailer chose who got its "Type A" campaigns, and it picked its best customers: targeted households were already spending **~$57/week vs ~$21/week** before the campaign. A naive comparison therefore credits the campaign for customers who were already better.

**Method:** a propensity model (pre-campaign behavior → probability of being targeted), then 1:1 nearest-neighbor matching (caliper 0.2 SD), then difference-in-differences on weekly spend (campaign weeks minus the 8 weeks before), with a bootstrap 95% CI. Matching cut the standardized difference in prior spend from **0.93 to −0.08**. Inverse-propensity weighting was tried first, but overlap was thin and a few controls got huge weights, so balance got worse.

| Campaign | Naive lift ($/week) | Matched DiD ($/week) | 95% CI |
|---|---|---|---|
| 8 (weeks 20–26) | +33.9 | **+3.9** (~7%) | 1.6 to 6.5 |
| 13 (weeks 33–39) | +37.4 | **+3.9** (~7%) | 1.4 to 6.2 |
| 18 (weeks 45–52, holidays) | +36.7 | **+1.0** | −1.2 to 3.1 |

For campaign 18, matching left a larger gap in prior spend (standardized difference −0.29), so that estimate is the least reliable of the three.

![campaigns](reports/figures/campaign_impact.png)

**Takeaway:** the campaigns probably do lift spend a little, but roughly 10× less than a naive dashboard would show. Observational estimates still rest on "no unmeasured confounders," and this is exactly why the next step is a randomized test.

## 6. Who should get a retention offer?

Expected net value of an offer = `P(churn) × save rate × margin × value at risk − offer cost`, where value at risk = last-quarter spend minus the CLV model's p10. Assumptions: **save rate 20%, margin 30%, offer cost $5**. These are stated up front, and the save rate is exactly what the A/B test would measure.

Scored against what actually happened in the test period:

| Strategy (same budget: 217 households) | Realized net value |
|---|---|
| **Model: expected net value** | **+$1,003** |
| Rule: highest past spend | +$103 |
| Model: churn probability only | −$363 |
| Random | −$550 |
| Offer to every active household | −$5,697 |

Ranking by churn risk alone loses money because many high-risk households have little spend to save. The expected-value ranking stays positive in all 9 sensitivity scenarios (save rate 10–30% × offer cost $2.50–$10; see `reports/metrics_targeting.json`).

![targeting](reports/figures/targeting_value_curve.png)

## 7. A/B test design for the retention offer

- **Population:** top 30% of active households by churn risk (baseline churn 33%).
- **Randomization:** household level, 50/50 offer vs holdout, fixed 13-week duration (no peeking).
- **Primary metric:** 13-week churn rate. **Secondary:** spend per household. **Guardrails:** offer cost and margin per household, opt-out rate. Check the 50/50 split (sample-ratio mismatch) before reading results.
- **Sample size** (α = 0.05, power = 0.8): a 20% relative churn reduction (33% → 27%) needs **743 per arm**; a 15% reduction needs 1,343.
- **CUPED** with prior-quarter spend as the covariate cuts the spend metric's variance by **23%**. Detecting a $20 lift drops from 1,973 to **1,525 households per arm**.
- With only ~700 households in the target group, this dataset could not power the test on its own. A national retailer's loyalty base easily could.

![ab](reports/figures/ab_test_sample_size.png)

## 8. Running on GCP (BigQuery)

```bash
gcloud auth application-default login
python gcp/load_to_bigquery.py  --project YOUR_PROJECT --dataset retail_loyalty
python gcp/score_to_bigquery.py --project YOUR_PROJECT --dataset retail_loyalty --snapshot-week 52
```

`score_to_bigquery.py` runs `sql/features.sql` *inside* BigQuery, scores every active household with the saved models, and writes a `member_scores` table (churn probability, predicted CLV with p10–p90, segment, expected net value, and an offer flag) for dashboards or campaign tools. To refresh weekly, run it as a Cloud Run job on Cloud Scheduler.

## How to run locally

```bash
pip install -r requirements.txt
python run_all.py        # downloads the data, runs everything (~15 s), writes reports/
```

Outputs: `reports/metrics.json` (every number in this README), `reports/figures/`, and `reports/member_scores.csv` (latest-week scores).

## Limitations and next steps

- One year of data, so only one train/test pair over time, and the test quarter includes the holidays. With more history: rolling backtests.
- The churn label is a spend-drop definition, which suits grocery. For a paid membership, the label would be non-renewal.
- Campaign effects are observational. The bootstrap CI does not include uncertainty from estimating the propensity model, so treat the CIs as approximate.
- Targeting depends on an assumed save rate. Next step: run the A/B test, then fit an **uplift model** (T-learner / causal forest) on the randomized data to target *persuadable* customers rather than just risky ones.
- CLV intervals under-cover (72% vs 80%). Add conformal calibration.

## Project structure

```
├── run_all.py
├── sql/features.sql            # one feature query for DuckDB and BigQuery
├── src/
│   ├── prepare_data.py         # download + Parquet
│   ├── features.py             # snapshots
│   ├── segment.py              # K-Means
│   ├── train_models.py         # churn + CLV + figures
│   ├── campaign_impact.py      # propensity matching + DiD
│   ├── targeting.py            # expected-value targeting
│   ├── ab_test_design.py       # power + CUPED
│   ├── score.py                # batch scoring
│   └── plot_style.py
├── gcp/
│   ├── load_to_bigquery.py
│   └── score_to_bigquery.py
└── reports/
    ├── metrics*.json
    └── figures/
```
