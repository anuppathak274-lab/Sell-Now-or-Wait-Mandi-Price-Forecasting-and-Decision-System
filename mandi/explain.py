"""Explainability without extra dependencies.

* permutation_importance_table  - global: which inputs the model relies on.
* group_contributions           - local: for ONE recommendation, how much each
  family of signals moves the forecast relative to "typical conditions"
  (every feature in the group replaced by its training median).
  It is a what-if attribution, not Shapley values; see extras/shap_lightgbm_example.py
  for a SHAP version once you can install lightgbm + shap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .features import FEATURE_GROUPS

_FEATURE_TO_GROUP = {f: g for g, cols in FEATURE_GROUPS.items() for f in cols}

DIRECTION_TEXT = {
    "Recent price momentum": ("recent price momentum is pushing prices up", "recent price momentum is pulling prices down"),
    "Price vs. its normal level": ("prices are below their usual level, so they tend to recover", "prices are above their usual level, so they tend to ease"),
    "Seasonal pattern": ("the usual seasonal pattern points up", "the usual seasonal pattern points down"),
    "Arrivals (supply)": ("arrivals are tight, which supports prices", "arrivals are heavy, which weighs on prices"),
    "Rain and weather": ("recent rain and weather point to supply stress", "recent rain and weather point to ample supply"),
    "News and policy signals": ("news and policy signals are price-positive", "news and policy signals are price-negative"),
    "Price volatility": ("recent volatility favours higher prices", "recent volatility favours lower prices"),
}


def reference_values(X_train: pd.DataFrame) -> dict:
    return {c: float(X_train[c].median()) for c in X_train.columns
            if c not in ("crop", "market") and X_train[c].notna().any()}


def group_contributions(model, X_row: pd.DataFrame, ref: dict, groups=FEATURE_GROUPS) -> dict:
    """Change in the median log-return forecast caused by each signal family."""
    base = float(model.predict_median(X_row)[0])
    out = {}
    for name, cols in groups.items():
        X2 = X_row.copy()
        for c in cols:
            if c in X2 and c in ref:
                X2[c] = ref[c]
        out[name] = base - float(model.predict_median(X2)[0])
    return dict(sorted(out.items(), key=lambda kv: -abs(kv[1])))


def plain_language(contribs: dict, h: int, top: int = 3, min_abs: float = 0.003) -> list[str]:
    lines = []
    for name, v in list(contribs.items())[:top]:
        if abs(v) < min_abs:
            continue
        up, down = DIRECTION_TEXT[name]
        lines.append(f"{name}: {up if v > 0 else down} ({v:+.1%} over {h} week(s))")
    return lines or ["No single signal family stands out; the forecast is close to typical conditions."]


def permutation_importance_table(model, X: pd.DataFrame, y: pd.Series, n_repeats: int = 5,
                                 seed: int = 0) -> pd.DataFrame:
    r = permutation_importance(model, X, y, scoring="neg_mean_absolute_error",
                               n_repeats=n_repeats, random_state=seed)
    t = pd.DataFrame({"feature": X.columns, "importance": r.importances_mean, "std": r.importances_std})
    t["group"] = t["feature"].map(_FEATURE_TO_GROUP).fillna("Crop / market identity")
    return t.sort_values("importance", ascending=False).reset_index(drop=True)


def group_importance(table: pd.DataFrame) -> pd.DataFrame:
    g = table.groupby("group", as_index=False)["importance"].sum()
    return g.sort_values("importance", ascending=False).reset_index(drop=True)
