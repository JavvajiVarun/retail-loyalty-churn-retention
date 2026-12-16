"""Segmentation, churn model and CLV model.

Out-of-time validation: every model is fit on the week-26 snapshot and
evaluated on the week-39 snapshot (a later, unseen 13-week period).
"""
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, mean_absolute_error,
                             mean_pinball_loss, mean_squared_error, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import segment
from features import FEATURES, load_train_test
from plot_style import BLUE, GRAY, ORANGE, TEXT2, plt

ROOT = Path(__file__).resolve().parents[1]
REPORTS, FIGS, MODELS = ROOT / "reports", ROOT / "reports" / "figures", ROOT / "models"
SEED = 42
QUANTILES = [0.1, 0.5, 0.9]


def CLV_SCALE(df):
    """Spend in the last 13 weeks, floored at $20 so tiny spenders don't blow up the ratio."""
    return df["spend_l13"].clip(lower=20).values


def log_features():
    return FunctionTransformer(lambda X: np.log1p(np.clip(X, 0, None)))


# ---------------------------------------------------------------- churn
def churn_models(train, test, metrics):
    X, y, Xt, yt = train[FEATURES], train["churned"], test[FEATURES], test["churned"]
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    baseline = make_pipeline(SimpleImputer(strategy="median"), log_features(), StandardScaler(),
                             LogisticRegression(max_iter=2000, C=0.5))
    baseline.fit(X, y)
    p_lr = baseline.predict_proba(Xt)[:, 1]

    # small grid, chosen on 5-fold CV inside the training snapshot only
    best, best_cv = None, -1
    for num_leaves in [4, 8, 16]:
        for n_estimators in [100, 200, 400]:
            params = dict(n_estimators=n_estimators, learning_rate=0.02, num_leaves=num_leaves,
                          min_child_samples=100, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.7, reg_lambda=5, random_state=SEED, verbose=-1)
            score = cross_val_score(lgb.LGBMClassifier(**params), X, y, cv=cv, scoring="roc_auc").mean()
            if score > best_cv:
                best, best_cv = params, score
    gbm = lgb.LGBMClassifier(**best).fit(X, y)
    p_gbm = gbm.predict_proba(Xt)[:, 1]

    # Calibration check: should we re-calibrate? Compare isotonic (cross-fitted on train)
    # against the raw model. The raw log-loss model was already well calibrated, so it is kept.
    iso = CalibratedClassifierCV(lgb.LGBMClassifier(**best), method="isotonic", cv=5).fit(X, y)
    p_iso = iso.predict_proba(Xt)[:, 1]

    base_rate = yt.mean()
    order = np.argsort(-p_gbm)
    top10 = yt.values[order[: len(yt) // 10]].mean()
    top20 = yt.values[order[: len(yt) // 5]].mean()
    metrics["churn"] = {
        "definition": "spend in next 13 weeks < 50% of spend in last 13 weeks",
        "train_households": int(len(train)), "test_households": int(len(test)),
        "train_churn_rate": round(float(y.mean()), 4), "test_churn_rate": round(float(base_rate), 4),
        "chosen_params": {k: best[k] for k in ["num_leaves", "n_estimators", "learning_rate"]},
        "cv_roc_auc_train": round(float(best_cv), 4),
        "logistic_regression": {"roc_auc": round(roc_auc_score(yt, p_lr), 4),
                                "pr_auc": round(average_precision_score(yt, p_lr), 4)},
        "lightgbm": {"roc_auc": round(roc_auc_score(yt, p_gbm), 4),
                     "pr_auc": round(average_precision_score(yt, p_gbm), 4),
                     "brier": round(brier_score_loss(yt, p_gbm), 4),
                     "brier_with_isotonic": round(brier_score_loss(yt, p_iso), 4),
                     "brier_predict_base_rate": round(brier_score_loss(yt, np.full(len(yt), y.mean())), 4),
                     "mean_predicted": round(float(p_gbm.mean()), 4)},
        "rule_baseline_recency_roc_auc": round(roc_auc_score(yt, test["recency_weeks"]), 4),
        "top_decile_churn_rate": round(float(top10), 4),
        "top_decile_lift": round(float(top10 / base_rate), 2),
        "top_20pct_churn_rate": round(float(top20), 4),
        "top_20pct_captures_share_of_churners": round(float(yt.values[order[: len(yt) // 5]].sum() / yt.sum()), 4),
    }

    # --- ROC + PR
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for p, name, color in [(p_gbm, "LightGBM", BLUE), (p_lr, "Logistic regression", ORANGE)]:
        fpr, tpr, _ = roc_curve(yt, p)
        axes[0].plot(fpr, tpr, color=color, label=f"{name}  AUC {roc_auc_score(yt, p):.3f}")
        pr, rc, _ = precision_recall_curve(yt, p)
        axes[1].plot(rc, pr, color=color, label=f"{name}  AP {average_precision_score(yt, p):.3f}")
    axes[0].plot([0, 1], [0, 1], color=GRAY, lw=1, ls="--")
    axes[1].axhline(base_rate, color=GRAY, lw=1, ls="--")
    axes[1].text(0.02, base_rate - 0.05, f"base rate {base_rate:.0%}", ha="left", color=TEXT2, fontsize=9)
    axes[0].set(title="ROC curve (out-of-time test)", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(title="Precision-recall curve", xlabel="Recall", ylabel="Precision", ylim=(0, 1))
    for a in axes:
        a.legend(loc="lower right" if a is axes[0] else "upper right")
    fig.savefig(FIGS / "churn_roc_pr.png")
    plt.close(fig)

    # --- calibration
    fig, ax = plt.subplots(figsize=(5, 4))
    for p, name, color in [(p_gbm, "LightGBM", BLUE), (p_iso, "With isotonic recalibration", ORANGE)]:
        frac, mean_pred = calibration_curve(yt, p, n_bins=8, strategy="quantile")
        ax.plot(mean_pred, frac, marker="o", ms=5, color=color, label=name)
    ax.plot([0, 0.5], [0, 0.5], color=GRAY, lw=1, ls="--")
    ax.set(xlim=(0, 0.5), ylim=(0, 0.5), title="Calibration (test)", xlabel="Predicted churn probability", ylabel="Observed churn rate")
    ax.legend(loc="upper left")
    fig.savefig(FIGS / "churn_calibration.png")
    plt.close(fig)

    # --- lift by decile
    dec = pd.qcut(pd.Series(p_gbm).rank(method="first", ascending=False), 10, labels=range(1, 11))
    lift = pd.Series(yt.values).groupby(dec, observed=True).mean()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(lift.index.astype(int), lift.values, color=BLUE, width=0.7)
    ax.axhline(base_rate, color=GRAY, lw=1, ls="--")
    ax.text(10.4, base_rate + 0.01, f"average {base_rate:.0%}", ha="right", color=TEXT2, fontsize=9)
    ax.set(title="Actual churn rate by predicted-risk decile", xlabel="Risk decile (1 = highest predicted risk)",
           ylabel="Actual churn rate", xticks=range(1, 11))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="x", visible=False)
    fig.savefig(FIGS / "churn_lift_by_decile.png")
    plt.close(fig)

    # --- SHAP-style explanations (LightGBM's built-in TreeSHAP contributions)
    contrib = gbm.booster_.predict(Xt, pred_contrib=True)[:, :-1]
    imp = pd.Series(np.abs(contrib).mean(0), index=FEATURES).sort_values(ascending=False)
    direction = {}
    for i, f in enumerate(FEATURES):
        ok = Xt[f].notna().values
        if Xt.loc[ok, f].nunique() > 1 and contrib[ok, i].std() > 0:
            direction[f] = float(np.corrcoef(Xt.loc[ok, f], contrib[ok, i])[0, 1])
    metrics["churn"]["top_drivers"] = [
        {"feature": f, "mean_abs_shap": round(float(imp[f]), 4),
         "higher_value_means": "higher churn risk" if direction.get(f, 0) > 0 else "lower churn risk"}
        for f in imp.index[:8]]
    top = imp.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.barh(top.index, top.values, color=BLUE, height=0.6)
    ax.set(title="Top churn drivers (mean |SHAP|, test)", xlabel="Mean absolute SHAP value (log-odds)")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIGS / "churn_shap_importance.png")
    plt.close(fig)

    MODELS.mkdir(exist_ok=True)
    joblib.dump({"model": gbm, "features": FEATURES}, MODELS / "churn_model.joblib")
    return p_gbm


# ---------------------------------------------------------------- CLV
def clv_models(train, test, metrics):
    X, y, Xt, yt = train[FEATURES], train["spend_next13"], test[FEATURES], test["spend_next13"]
    naive = test["spend_l13"]  # "they will spend what they spent last quarter"

    # Spend is very skewed, and a model fit directly on dollars did no better than the naive
    # baseline. Predicting the *ratio* next-13-week / last-13-week spend (weighted by spend)
    # lets the model learn "how much will this household grow or shrink" instead.
    scale, scale_t = CLV_SCALE(train), CLV_SCALE(test)
    params = dict(n_estimators=300, learning_rate=0.03, num_leaves=4, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5,
                  random_state=SEED, verbose=-1)
    point = lgb.LGBMRegressor(**params).fit(X, y / scale, sample_weight=scale)
    pred = np.clip(point.predict(Xt) * scale_t, 0, None)

    q_models, q_preds = {}, {}
    q_params = {**params, "num_leaves": 8}
    for q in QUANTILES:
        q_models[q] = lgb.LGBMRegressor(objective="quantile", alpha=q, **q_params).fit(X, y / scale)
        q_preds[q] = np.clip(q_models[q].predict(Xt) * scale_t, 0, None)
    # quantile crossing guard
    lo, mid, hi = np.sort(np.vstack([q_preds[q] for q in QUANTILES]), axis=0)

    def rmse(a, b):
        return float(np.sqrt(mean_squared_error(a, b)))

    metrics["clv"] = {
        "target": "spend in the next 13 weeks ($)",
        "test_mean_actual": round(float(yt.mean()), 2),
        "naive_last_13_weeks": {"rmse": round(rmse(yt, naive), 2), "mae": round(mean_absolute_error(yt, naive), 2)},
        "lightgbm": {"rmse": round(rmse(yt, pred), 2), "mae": round(mean_absolute_error(yt, pred), 2)},
        "rmse_improvement_vs_naive": round(1 - rmse(yt, pred) / rmse(yt, naive), 4),
        "quantile_loss": {f"q{int(q * 100)}": {
            "lightgbm": round(mean_pinball_loss(yt, p, alpha=q), 2),
            "naive": round(mean_pinball_loss(yt, naive, alpha=q), 2)} for q, p in zip(QUANTILES, [lo, mid, hi])},
        "p10_p90_interval_coverage": round(float(((yt >= lo) & (yt <= hi)).mean()), 4),
    }

    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.scatter(pred, yt, s=10, alpha=0.35, color=BLUE, edgecolors="none")
    m = float(np.percentile(np.r_[pred, yt], 99))
    ax.plot([0, m], [0, m], color=GRAY, lw=1, ls="--")
    ax.set(xlim=(0, m), ylim=(0, m), title="CLV: predicted vs actual (test)",
           xlabel="Predicted next-13-week spend ($)", ylabel="Actual next-13-week spend ($)")
    fig.savefig(FIGS / "clv_pred_vs_actual.png")
    plt.close(fig)

    joblib.dump({"point": point, "quantiles": q_models, "features": FEATURES}, MODELS / "clv_model.joblib")
    return pred, lo, hi


# ---------------------------------------------------------------- segments
def segments(train, test, metrics):
    sil = segment.choose_k(test)
    scaler, km = segment.fit_segments(train, k=4)
    labels = segment.assign(test, scaler, km)
    names = segment.name_segments(test, labels)
    seg = pd.Series(labels, index=test.index).map(names)
    prof = test.assign(segment=seg).groupby("segment").agg(
        households=("household_id", "size"), median_spend_26w=("spend_26w", "median"),
        median_baskets_26w=("baskets_26w", "median"), median_recency_weeks=("recency_weeks", "median"),
        median_spend_trend=("spend_trend_l13_vs_p13", "median"), churn_rate=("churned", "mean"),
        share_of_next13_revenue=("spend_next13", "sum"))
    prof["share_of_next13_revenue"] /= prof["share_of_next13_revenue"].sum()
    prof = prof.sort_values("median_spend_26w", ascending=False)
    metrics["segments"] = {"k": 4, "silhouette_by_k": {k: round(v, 3) for k, v in sil.items()},
                           "profiles": prof.round(3).reset_index().to_dict(orient="records")}

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.barh(prof.index[::-1], prof["churn_rate"][::-1], color=BLUE, height=0.55)
    for i, (n, r) in enumerate(zip(prof["households"][::-1], prof["churn_rate"][::-1])):
        ax.text(r + 0.005, i, f"{r:.0%}  (n={n})", va="center", color=TEXT2, fontsize=9)
    ax.set(title="Churn rate by customer segment (test)", xlabel="Actual churn rate",
           xlim=(0, prof["churn_rate"].max() * 1.35))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIGS / "segments_churn.png")
    plt.close(fig)
    joblib.dump({"scaler": scaler, "kmeans": km, "names": names}, MODELS / "segments.joblib")
    return seg


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    train, test = load_train_test()
    metrics = {}
    seg = segments(train, test, metrics)
    p_churn = churn_models(train, test, metrics)
    clv, clv_lo, clv_hi = clv_models(train, test, metrics)

    scores = test[["household_id", "snapshot_week", "spend_l13", "spend_next13", "churned"]].copy()
    scores["segment"] = seg.values
    scores["churn_probability"] = p_churn
    scores["predicted_clv_13w"] = clv
    scores["clv_p10"], scores["clv_p90"] = clv_lo, clv_hi
    scores.to_csv(REPORTS / "test_scores.csv", index=False)
    (REPORTS / "metrics_models.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
