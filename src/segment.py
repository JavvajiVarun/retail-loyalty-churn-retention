"""Unsupervised customer segmentation with K-Means."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEGMENT_FEATURES = ["spend_26w", "baskets_26w", "avg_basket_value", "recency_weeks",
                    "distinct_departments", "discount_share", "private_label_share",
                    "spend_trend_l13_vs_p13"]
LOG_FEATURES = ["spend_26w", "baskets_26w", "avg_basket_value", "spend_trend_l13_vs_p13"]


def _matrix(df: pd.DataFrame) -> np.ndarray:
    X = df[SEGMENT_FEATURES].copy().fillna(0)
    for c in LOG_FEATURES:
        X[c] = np.log1p(X[c].clip(lower=0))
    return X.values


def choose_k(df: pd.DataFrame, ks=range(3, 8), seed=42) -> dict:
    X = StandardScaler().fit_transform(_matrix(df))
    return {k: float(silhouette_score(X, KMeans(k, n_init=10, random_state=seed).fit_predict(X)))
            for k in ks}


def fit_segments(df: pd.DataFrame, k: int = 4, seed: int = 42):
    scaler = StandardScaler().fit(_matrix(df))
    km = KMeans(k, n_init=10, random_state=seed).fit(scaler.transform(_matrix(df)))
    return scaler, km


def assign(df: pd.DataFrame, scaler, km) -> np.ndarray:
    return km.predict(scaler.transform(_matrix(df)))


def name_segments(df: pd.DataFrame, labels: np.ndarray) -> dict:
    """Give each cluster a business name from its profile (rule-based, so it stays
    stable if cluster numbering changes)."""
    prof = df.assign(seg=labels).groupby("seg")[SEGMENT_FEATURES].median()
    names, used = {}, set()
    order = prof["spend_26w"].sort_values(ascending=False).index.tolist()
    top = order[0]
    names[top] = "Loyal high-value"
    used.add(top)
    rest = [s for s in order if s not in used]
    # lowest frequency / most lapsed among the rest
    lapsed = prof.loc[rest, "baskets_26w"].idxmin()
    names[lapsed] = "Light / lapsing"
    rest.remove(lapsed)
    if rest:
        # households whose spend jumped vs the prior 13 weeks (new or ramping up)
        new = prof.loc[rest, "spend_trend_l13_vs_p13"].idxmax()
        names[new] = "New / ramping up"
        rest.remove(new)
    for i, s in enumerate(rest):
        names[s] = "Regular mid-value" if i == 0 else f"Segment {s}"
    return names
