"""Rolling-origin (walk-forward) backtest, metrics and significance tests.

Why not a random train/test split? Prices are autocorrelated: a random split
puts next week's price in the training set while testing on this week, which
leaks the future and inflates accuracy. Here every model is trained ONLY on
rows whose target was already observed at the retraining date, then used for
the following block of weeks, then retrained with the new data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .config import ALPHA, CALIBRATION_WEEKS, HORIZONS, RETRAIN_EVERY_WEEKS, TEST_START
from .features import make_xy
from .models import ConformalQuantileForecaster, make_gbm, make_ridge

MODELS = ["naive", "seasonal_naive", "ridge", "gbm", "gbm_q50"]
MODEL_LABELS = {"naive": "Naive (no change)", "seasonal_naive": "Seasonal naive",
                "ridge": "Ridge (linear)", "gbm": "Gradient boosting",
                "gbm_q50": "GBM median (used for advice)"}


def split_masks(feat, usable, h, origin, cal_weeks):
    """Train / calibration masks for a model trained at `origin` for horizon h."""
    train_cut = origin - pd.Timedelta(weeks=h)        # target of these rows is known by `origin`
    cal_start = train_cut - pd.Timedelta(weeks=cal_weeks)
    seen = usable & (feat["week"] <= train_cut)
    fit = seen & (feat["week"] <= cal_start)
    cal = seen & (feat["week"] > cal_start)
    return fit, cal, train_cut


def rolling_origin_backtest(feat: pd.DataFrame, horizons=HORIZONS, test_start=TEST_START,
                            step_weeks=RETRAIN_EVERY_WEEKS, cal_weeks=CALIBRATION_WEEKS,
                            alpha=ALPHA, verbose=True) -> pd.DataFrame:
    weeks = np.sort(feat["week"].unique())
    test_weeks = weeks[weeks >= np.datetime64(test_start)]
    origins = test_weeks[::step_weeks]
    out = []
    for i, origin in enumerate(origins):
        origin = pd.Timestamp(origin)
        block_end = origin + pd.Timedelta(weeks=step_weeks)
        if verbose:
            print(f"  backtest block {i + 1}/{len(origins)}  origin {origin.date()}", flush=True)
        for h in horizons:
            X, y, usable = make_xy(feat, h)
            fit_m, cal_m, train_cut = split_masks(feat, usable, h, origin, cal_weeks)
            assert feat.loc[fit_m | cal_m, "week"].max() + pd.Timedelta(weeks=h) <= origin, "leakage"
            test_m = usable & (feat["week"] >= origin) & (feat["week"] < block_end)
            if fit_m.sum() < 200 or cal_m.sum() < 30 or test_m.sum() == 0:
                continue

            X_all, y_all = X[fit_m | cal_m], y[fit_m | cal_m]
            X_te = X[test_m]
            preds = {"naive": np.zeros(len(X_te)),
                     "seasonal_naive": X_te["seas_ret"].fillna(0.0).to_numpy()}
            ridge = make_ridge(list(X.columns)).fit(X_all, y_all)
            preds["ridge"] = ridge.predict(X_te)
            preds["gbm"] = make_gbm().fit(X_all, y_all).predict(X_te)

            cqr = ConformalQuantileForecaster(alpha).fit(X[fit_m], y[fit_m], X[cal_m], y[cal_m])
            q = cqr.predict(X_te)
            preds["gbm_q50"] = q["med"].to_numpy()

            block = feat.loc[test_m, ["series_id", "crop", "market", "week", "lp", "news_score"]].copy()
            block["crop"] = block["crop"].astype(str)
            block["market"] = block["market"].astype(str)
            block["h"] = h
            block["y_true"] = y[test_m].to_numpy()
            for name, p in preds.items():
                block[f"pred_{name}"] = p
            block["q_lo"], block["q_med"], block["q_hi"] = q["lo"].to_numpy(), q["med"].to_numpy(), q["hi"].to_numpy()
            block["raw_lo"], block["raw_hi"] = q["raw_lo"].to_numpy(), q["raw_hi"].to_numpy()
            out.append(block)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- metrics
def point_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    p_true = np.exp(pred["lp"] + pred["y_true"])
    for h, gh in pred.groupby("h"):
        naive_mae = None
        for m in MODELS:
            p_hat = np.exp(gh["lp"] + gh[f"pred_{m}"])
            err = (p_hat - p_true[gh.index]).abs()
            mae = err.mean()
            if m == "naive":
                naive_mae = mae
            nz = gh[f"pred_{m}"].abs() > 1e-9
            dir_acc = (np.sign(gh.loc[nz, f"pred_{m}"]) == np.sign(gh.loc[nz, "y_true"])).mean() if nz.any() else np.nan
            rows.append({"h": h, "model": m, "MAE_rs_per_qtl": mae,
                         "MAPE_pct": 100 * (err / p_true[gh.index]).mean(),
                         "RMSE_log_return": float(np.sqrt(((gh[f"pred_{m}"] - gh["y_true"]) ** 2).mean())),
                         "direction_accuracy": dir_acc,
                         "skill_vs_naive": 1 - mae / naive_mae})
    return pd.DataFrame(rows)


def interval_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for h, g in pred.groupby("h"):
        for label, lo, hi in [("raw quantile band", "raw_lo", "raw_hi"), ("conformal band", "q_lo", "q_hi")]:
            inside = (g["y_true"] >= g[lo]) & (g["y_true"] <= g[hi])
            width = (np.exp(g[hi]) - np.exp(g[lo])).mean()
            rows.append({"h": h, "interval": label, "coverage": inside.mean(),
                         "mean_width_pct_of_price": 100 * width})
    return pd.DataFrame(rows)


def diebold_mariano(pred: pd.DataFrame, model_a: str, model_b: str, h: int) -> dict:
    """H0: equal accuracy. Positive stat -> model_b has smaller absolute error.

    Losses are averaged over series within each week (series are correlated),
    then a Newey-West variance with h-1 lags handles overlapping horizons.
    """
    g = pred[pred["h"] == h]
    d = (g[f"pred_{model_a}"] - g["y_true"]).abs() - (g[f"pred_{model_b}"] - g["y_true"]).abs()
    d = d.groupby(g["week"]).mean().sort_index().to_numpy()
    T = len(d)
    if T < 10:
        return {"h": h, "dm_stat": np.nan, "p_value": np.nan}
    dc = d - d.mean()
    lag = max(h - 1, 0)
    var = float(np.dot(dc, dc) / T)
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        var += 2 * w * float(np.dot(dc[k:], dc[:-k]) / T)
    stat = d.mean() / np.sqrt(max(var, 1e-12) / T)
    return {"h": h, "dm_stat": float(stat), "p_value": float(2 * (1 - stats.norm.cdf(abs(stat))))}


def error_slices(pred: pd.DataFrame, shock_threshold: float = 0.5, h: int = 2) -> pd.DataFrame:
    """Where does the main model fail? By crop and by news-shock vs. calm weeks."""
    g = pred[pred["h"] == h].copy()
    g["abs_err_gbm"] = (g["pred_gbm_q50"] - g["y_true"]).abs()
    g["abs_err_naive"] = g["y_true"].abs()
    g["regime"] = np.where(g["news_score"].abs() >= shock_threshold, "news shock week", "calm week")
    rows = []
    for col in ("crop", "regime"):
        for k, s in g.groupby(col):
            rows.append({"slice": col, "value": k, "n": len(s),
                         "MAE_gbm_log_return": s["abs_err_gbm"].mean(),
                         "MAE_naive_log_return": s["abs_err_naive"].mean(),
                         "interval_coverage": ((s["y_true"] >= s["q_lo"]) & (s["y_true"] <= s["q_hi"])).mean()})
    return pd.DataFrame(rows)
