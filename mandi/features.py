"""Feature engineering. Every feature at week t uses data up to and including t only.

The target for horizon h is the log return  y_h = log P(t+h) - log P(t).
Predicting the return (not the level) makes all crops and mandis comparable and
lets one pooled model learn from every series.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import HORIZONS

BASE_FEATURES = [
    "crop", "market",
    "ret_1", "ret_2", "ret_4", "ret_8", "ret_13",
    "vol_4", "vol_13", "lp_dev13", "lp_dev52", "spread",
    "arr_chg_1", "arr_dev_4", "arr_dev_13",
    "rain_1w", "rain_4w", "rain_8w", "temp_4w",
    "news_score", "news_4w",
    "woy_sin", "woy_cos",
    "nat_ret_1", "nat_ret_4", "rel_to_nat",
]  # plus "seas_ret", added per horizon in make_xy

# Used for plain-language explanations. crop / market are not explained.
FEATURE_GROUPS = {
    "Recent price momentum": ["ret_1", "ret_2", "ret_4", "ret_8", "ret_13", "nat_ret_1", "nat_ret_4"],
    "Price vs. its normal level": ["lp_dev13", "lp_dev52", "rel_to_nat"],
    "Seasonal pattern": ["woy_sin", "woy_cos", "seas_ret"],
    "Arrivals (supply)": ["arr_chg_1", "arr_dev_4", "arr_dev_13"],
    "Rain and weather": ["rain_1w", "rain_4w", "rain_8w", "temp_4w"],
    "News and policy signals": ["news_score", "news_4w"],
    "Price volatility": ["vol_4", "vol_13", "spread"],
}


def build_features(panel: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    df = panel.sort_values(["series_id", "week"]).reset_index(drop=True).copy()
    for col in ("arrivals", "rain_mm", "temp_c", "news_score", "min_price", "max_price"):
        if col not in df:
            df[col] = np.nan

    def grp(col):
        return df.groupby("series_id", sort=False)[col]

    def roll(col, window, minp, how):
        return grp(col).transform(lambda s: getattr(s.rolling(window, min_periods=minp), how)())

    df["lp"] = np.log(df["modal"])
    for k in (1, 2, 4, 8, 13):
        df[f"ret_{k}"] = df["lp"] - grp("lp").shift(k)
    df["vol_4"] = roll("ret_1", 4, 3, "std")
    df["vol_13"] = roll("ret_1", 13, 8, "std")
    df["lp_dev13"] = df["lp"] - roll("lp", 13, 8, "mean")
    df["lp_dev52"] = df["lp"] - roll("lp", 52, 26, "mean")
    df["spread"] = (df["max_price"] - df["min_price"]) / df["modal"]

    df["_larr"] = np.log(df["arrivals"].where(df["arrivals"] > 0))
    df["arr_chg_1"] = df["_larr"] - grp("_larr").shift(1)
    df["arr_dev_4"] = df["_larr"] - roll("_larr", 4, 3, "mean")
    df["arr_dev_13"] = df["_larr"] - roll("_larr", 13, 8, "mean")

    df["rain_1w"] = df["rain_mm"]
    df["rain_4w"] = roll("rain_mm", 4, 3, "sum")
    df["rain_8w"] = roll("rain_mm", 8, 6, "sum")
    df["temp_4w"] = roll("temp_c", 4, 3, "mean")
    df["news_4w"] = roll("news_score", 4, 1, "sum")

    woy = df["week"].dt.isocalendar().week.astype(float).clip(upper=52)
    df["woy_sin"] = np.sin(2 * np.pi * woy / 52)
    df["woy_cos"] = np.cos(2 * np.pi * woy / 52)

    by = df.groupby(["crop", "week"])
    df["nat_ret_1"] = by["ret_1"].transform("mean")
    df["nat_ret_4"] = by["ret_4"].transform("mean")
    df["rel_to_nat"] = df["lp"] - by["lp"].transform("mean")

    for h in horizons:
        # price change over the SAME h weeks one year ago (known today)
        df[f"seas_ret_h{h}"] = grp("lp").shift(52 - h) - grp("lp").shift(52)
        # target: what happens next (never used as an input)
        df[f"y_h{h}"] = grp("lp").shift(-h) - df["lp"]

    df["crop"] = df["crop"].astype("category")
    df["market"] = df["market"].astype("category")
    return df.drop(columns=["_larr"])


def make_xy(df: pd.DataFrame, h: int):
    """Return X, y and a boolean mask of rows usable for training/evaluation."""
    X = df[BASE_FEATURES].copy()
    X["seas_ret"] = df[f"seas_ret_h{h}"]
    y = df[f"y_h{h}"]
    usable = df["ret_13"].notna() & df["lp"].notna() & y.notna()
    return X, y, usable
