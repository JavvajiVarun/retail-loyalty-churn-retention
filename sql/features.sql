-- Household-level features and labels for one snapshot week.
--
-- Parameters (filled in by src/features.py or gcp/score_to_bigquery.py):
--   {snapshot_week}  last week of history the model may see (features use the 26 weeks up to it)
--   {ds}             table prefix: '' for local DuckDB, 'project.dataset.' for BigQuery
--
-- Written in plain SQL so the same file runs on DuckDB locally and on BigQuery.
-- Only households that bought something in the last 13 weeks are scored ("active members").
--
-- Labels (for the 13 weeks after the snapshot):
--   spend_next13  total spend           -> CLV model target
--   churned       1 if spend_next13 < 50% of spend in the last 13 weeks (lapse / attrition)

WITH tx AS (
  SELECT t.*, p.department, p.brand
  FROM {ds}transactions t
  LEFT JOIN {ds}products p ON t.product_id = p.product_id
  WHERE t.week BETWEEN {snapshot_week} - 25 AND {snapshot_week}
),

hh AS (
  SELECT
    household_id,
    {snapshot_week} - MAX(week)                                              AS recency_weeks,
    {snapshot_week} - MIN(week)                                              AS weeks_since_first_26w,
    COUNT(DISTINCT basket_id)                                                AS baskets_26w,
    COUNT(DISTINCT CASE WHEN week >  {snapshot_week} - 13 THEN basket_id END) AS baskets_l13,
    COUNT(DISTINCT CASE WHEN week <= {snapshot_week} - 13 THEN basket_id END) AS baskets_p13,
    COUNT(DISTINCT CASE WHEN week >  {snapshot_week} - 4  THEN basket_id END) AS baskets_l4,
    SUM(sales_value)                                                         AS spend_26w,
    SUM(CASE WHEN week >  {snapshot_week} - 13 THEN sales_value ELSE 0 END)  AS spend_l13,
    SUM(CASE WHEN week <= {snapshot_week} - 13 THEN sales_value ELSE 0 END)  AS spend_p13,
    SUM(CASE WHEN week >  {snapshot_week} - 4  THEN sales_value ELSE 0 END)  AS spend_l4,
    COUNT(DISTINCT week)                                                     AS active_weeks_26w,
    COUNT(DISTINCT CASE WHEN week > {snapshot_week} - 8 THEN week END)       AS active_weeks_l8,
    COUNT(DISTINCT product_id)                                               AS distinct_products,
    COUNT(DISTINCT department)                                               AS distinct_departments,
    COUNT(DISTINCT store_id)                                                 AS distinct_stores,
    SUM(CASE WHEN brand = 'Private' THEN sales_value ELSE 0 END)             AS private_label_spend,
    SUM(retail_disc)                                                         AS retail_discount_26w,
    SUM(coupon_disc + coupon_match_disc)                                     AS coupon_discount_26w,
    COUNT(DISTINCT CASE WHEN coupon_used = 1 THEN basket_id END)             AS coupon_baskets_26w
  FROM tx
  GROUP BY household_id
),

camp AS (
  SELECT
    c.household_id,
    COUNT(*)                                                       AS campaigns_26w,
    SUM(CASE WHEN d.campaign_type = 'Type A' THEN 1 ELSE 0 END)    AS type_a_campaigns_26w
  FROM {ds}campaigns c
  JOIN {ds}campaign_descriptions d ON c.campaign_id = d.campaign_id
  WHERE d.start_week BETWEEN {snapshot_week} - 25 AND {snapshot_week}
  GROUP BY c.household_id
),

red AS (
  SELECT household_id, COUNT(*) AS coupon_redemptions_26w
  FROM {ds}coupon_redemptions
  WHERE week BETWEEN {snapshot_week} - 25 AND {snapshot_week}
  GROUP BY household_id
),

future AS (
  SELECT household_id, SUM(sales_value) AS spend_next13, COUNT(DISTINCT basket_id) AS baskets_next13
  FROM {ds}transactions
  WHERE week BETWEEN {snapshot_week} + 1 AND {snapshot_week} + 13
  GROUP BY household_id
)

SELECT
  {snapshot_week}                                                                  AS snapshot_week,
  hh.*,
  CASE WHEN hh.baskets_26w > 0 THEN hh.spend_26w / hh.baskets_26w END             AS avg_basket_value,
  CASE WHEN hh.spend_p13 > 0 THEN hh.spend_l13 / hh.spend_p13 END                 AS spend_trend_l13_vs_p13,
  CASE WHEN hh.baskets_p13 > 0 THEN 1.0 * hh.baskets_l13 / hh.baskets_p13 END     AS basket_trend_l13_vs_p13,
  CASE WHEN hh.spend_l13 > 0 THEN (hh.spend_l4 / 4.0) / (hh.spend_l13 / 13.0) END AS spend_trend_l4_vs_l13,
  CASE WHEN hh.spend_26w > 0 THEN hh.private_label_spend / hh.spend_26w END       AS private_label_share,
  CASE WHEN hh.spend_26w > 0
       THEN (hh.retail_discount_26w + hh.coupon_discount_26w) / (hh.spend_26w + hh.retail_discount_26w + hh.coupon_discount_26w)
  END                                                                              AS discount_share,
  CASE WHEN hh.baskets_26w > 0 THEN 1.0 * hh.coupon_baskets_26w / hh.baskets_26w END AS coupon_basket_share,
  COALESCE(camp.campaigns_26w, 0)                                                  AS campaigns_26w,
  COALESCE(camp.type_a_campaigns_26w, 0)                                           AS type_a_campaigns_26w,
  COALESCE(red.coupon_redemptions_26w, 0)                                          AS coupon_redemptions_26w,
  dem.age, dem.income, dem.home_ownership, dem.marital_status,
  dem.household_size, dem.household_comp, dem.kids_count,
  COALESCE(future.spend_next13, 0)                                                 AS spend_next13,
  COALESCE(future.baskets_next13, 0)                                               AS baskets_next13,
  CASE WHEN COALESCE(future.spend_next13, 0) < 0.5 * hh.spend_l13 THEN 1 ELSE 0 END AS churned
FROM hh
LEFT JOIN camp             ON hh.household_id = camp.household_id
LEFT JOIN red              ON hh.household_id = red.household_id
LEFT JOIN {ds}demographics dem ON hh.household_id = dem.household_id
LEFT JOIN future           ON hh.household_id = future.household_id
WHERE hh.spend_l13 > 0
ORDER BY hh.household_id
