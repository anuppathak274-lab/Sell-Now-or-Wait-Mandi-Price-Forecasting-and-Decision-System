"""Forecasting models. All predict the h-week log return of the mandi price.

naive            : price stays where it is (return 0)
seasonal_naive   : repeat last year's price change over the same weeks
ridge            : regularised linear model on the engineered features
gbm              : gradient-boosted trees (point forecast)
CQR forecaster   : quantile gradient boosting + split-conformal calibration
                   (conformalized quantile regression, Romano et al. 2019) ->
                   median + a prediction interval with a coverage guarantee.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL = ["crop", "market"]

GB_PARAMS = dict(learning_rate=0.05, max_iter=200, max_depth=4, min_samples_leaf=30,
                 l2_regularization=1.0, random_state=0)


def make_gbm(**overrides) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(categorical_features="from_dtype",
                                         **{**GB_PARAMS, **overrides})


def make_ridge(columns) -> Pipeline:
    numeric = [c for c in columns if c not in CATEGORICAL]
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("ridge", Ridge(alpha=10.0))])


class ConformalQuantileForecaster:
    """Median forecast plus a calibrated (1 - alpha) prediction interval."""

    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha
        self.lo = make_gbm(loss="quantile", quantile=alpha / 2)
        self.med = make_gbm(loss="quantile", quantile=0.5)
        self.hi = make_gbm(loss="quantile", quantile=1 - alpha / 2)
        self.qhat = 0.0

    def fit(self, X_fit, y_fit, X_cal, y_cal):
        for m in (self.lo, self.med, self.hi):
            m.fit(X_fit, y_fit)
        lo_c, hi_c = self.lo.predict(X_cal), self.hi.predict(X_cal)
        y_c = np.asarray(y_cal)
        scores = np.maximum(lo_c - y_c, y_c - hi_c)         # how far outside the raw band
        n = len(scores)
        level = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
        self.qhat = float(np.quantile(scores, level, method="higher"))
        return self

    def predict(self, X) -> pd.DataFrame:
        raw_lo, raw_hi, med = self.lo.predict(X), self.hi.predict(X), self.med.predict(X)
        lo = np.minimum(raw_lo - self.qhat, med)
        hi = np.maximum(raw_hi + self.qhat, med)
        return pd.DataFrame({"lo": lo, "med": med, "hi": hi,
                             "raw_lo": np.minimum(raw_lo, raw_hi), "raw_hi": np.maximum(raw_lo, raw_hi)},
                            index=getattr(X, "index", None))

    def predict_median(self, X) -> np.ndarray:
        return self.med.predict(X)
