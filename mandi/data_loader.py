"""Loading and cleaning mandi price data (works on real Agmarknet exports)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import COMMODITY_PATTERNS, MARKET_PATTERNS, MARKETS


# ------------------------------------------------------------------ helpers
def _norm(col) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(col).strip().lower()).strip("_")


def parse_dates(s: pd.Series) -> pd.Series:
    """ISO dates (2024-03-31) are read as year-month-day; everything else as
    day-first (31/03/2024), the Agmarknet convention. Unparseable -> NaT."""
    s = s.astype(str).str.strip()
    iso = pd.to_datetime(s, errors="coerce", format="ISO8601")
    other = pd.to_datetime(s, dayfirst=True, errors="coerce", format="mixed")
    return iso.fillna(other)


def to_week_end(dates: pd.Series) -> pd.Series:
    """Snap dates to the Sunday that ends their week (the project's weekly key)."""
    return dates.dt.to_period("W-SUN").dt.end_time.dt.normalize()


def _map_labels(labels: pd.Series, patterns: dict[str, str]) -> pd.Series:
    out = pd.Series(np.nan, index=labels.index, dtype=object)
    low = labels.astype(str).str.strip().str.lower()
    for canonical, pat in patterns.items():
        hit = low.str.contains(pat, regex=True) & out.isna()
        out[hit] = canonical
    return out


def _interp_short_gaps(s: pd.Series, max_gap: int, log: bool = False) -> pd.Series:
    """Interpolate gaps of at most `max_gap` points; longer gaps stay NaN."""
    x = np.log(s) if log else s.copy()
    filled = x.interpolate(limit_area="inside")
    isna = s.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("sum")
    filled[isna & (run_len > max_gap)] = np.nan
    return np.exp(filled) if log else filled


def _week_arrivals(s: pd.Series) -> float:
    m = s.mean()
    return float(m * len(s)) if pd.notna(m) else np.nan


# ------------------------------------------------------------------ loading
def load_agmarknet_csv(paths: Iterable[str | Path]) -> pd.DataFrame:
    """Read one or more Agmarknet / data.gov.in CSV exports into one raw frame."""
    frames = [pd.read_csv(p, dtype=str) for p in paths]
    return pd.concat(frames, ignore_index=True)


def standardise_columns(raw: pd.DataFrame) -> pd.DataFrame:
    """Map the column names used by different Agmarknet exports to one schema."""
    cols = {_norm(c): c for c in raw.columns}

    def pick(pred):
        for n, orig in cols.items():
            if pred(n):
                return orig
        return None

    date_c = (pick(lambda n: n in ("arrival_date", "price_date", "date"))
              or pick(lambda n: "date" in n))
    modal_c = pick(lambda n: "modal" in n)
    min_c = pick(lambda n: n.startswith("min"))
    max_c = pick(lambda n: n.startswith("max"))
    arr_c = pick(lambda n: "arrival" in n and "date" not in n)
    mkt_c = pick(lambda n: n == "market" or n.startswith("market"))
    com_c = pick(lambda n: n.startswith("commodity"))
    missing = [name for name, c in [("date", date_c), ("modal price", modal_c),
                                    ("market", mkt_c), ("commodity", com_c)] if c is None]
    if missing:
        raise ValueError(f"Could not find columns for {missing} in {list(raw.columns)}")

    df = pd.DataFrame({
        "date": parse_dates(raw[date_c]),
        "market_raw": raw[mkt_c],
        "commodity_raw": raw[com_c],
        "modal_price": pd.to_numeric(raw[modal_c], errors="coerce"),
        "min_price": pd.to_numeric(raw[min_c], errors="coerce") if min_c else np.nan,
        "max_price": pd.to_numeric(raw[max_c], errors="coerce") if max_c else np.nan,
        "arrivals": pd.to_numeric(raw[arr_c], errors="coerce") if arr_c else np.nan,
    })
    return df


def standardise_arrivals(raw: pd.DataFrame) -> pd.DataFrame:
    """For exports where arrivals (tonnes) come in a SEPARATE file from prices,
    as in the CEDA Agmarknet download."""
    cols = {_norm(c): c for c in raw.columns}

    def pick(pred):
        return next((orig for n, orig in cols.items() if pred(n)), None)

    date_c = pick(lambda n: n in ("arrival_date", "price_date", "date")) or pick(lambda n: "date" in n)
    qty_c = pick(lambda n: ("arrival" in n or "quantity" in n or "qty" in n) and "date" not in n)
    mkt_c = pick(lambda n: n == "market" or n.startswith("market"))
    com_c = pick(lambda n: n.startswith("commodity"))
    missing = [k for k, c in [("date", date_c), ("arrival quantity", qty_c), ("market", mkt_c),
                              ("commodity", com_c)] if c is None]
    if missing:
        raise ValueError(f"Could not find columns for {missing} in {list(raw.columns)}")
    return pd.DataFrame({"date": parse_dates(raw[date_c]), "market_raw": raw[mkt_c],
                         "commodity_raw": raw[com_c],
                         "arrivals": pd.to_numeric(raw[qty_c], errors="coerce")})


def _load_exogenous(path, value_cols: dict[str, str], key: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["week"] = to_week_end(parse_dates(df["week"] if "week" in df else df["date"]))
    return df.groupby([key, "week"], as_index=False).agg(value_cols)


def load_weather_csv(path) -> pd.DataFrame:
    """Columns: week|date, state, rain_mm, temp_c. Daily rows are aggregated weekly."""
    return _load_exogenous(path, {"rain_mm": "sum", "temp_c": "mean"}, "state")


def load_news_csv(path) -> pd.DataFrame:
    """Columns: week|date, crop, news_score (-1 price-lowering ... +1 price-raising)."""
    return _load_exogenous(path, {"news_score": "mean"}, "crop")


# ------------------------------------------------------------------ cleaning
def clean_prices(raw: pd.DataFrame, max_gap_weeks: int = 3, arrivals_raw: pd.DataFrame | None = None):
    """Raw daily rows -> regular weekly panel + a data-quality report (dict).

    `arrivals_raw` is optional: pass the separate arrivals file when your export
    keeps arrivals apart from prices (weekly totals then replace any in-file arrivals).

    Steps: standardise columns -> merge spelling variants -> drop duplicates and
    unusable rows -> remove daily typos (price 3x above/below the week's median)
    -> weekly aggregation -> flag weekly outliers against a rolling median ->
    interpolate gaps up to `max_gap_weeks` -> leave longer gaps as NaN.
    """
    rep: dict = {}
    df = standardise_columns(raw)
    rep["raw_rows"] = int(len(df))
    rep["raw_distinct_commodity_labels"] = int(df["commodity_raw"].nunique())
    rep["raw_distinct_market_labels"] = int(df["market_raw"].nunique())

    n0 = len(df)
    df = df.drop_duplicates()
    rep["duplicate_rows_removed"] = int(n0 - len(df))

    df["commodity"] = _map_labels(df["commodity_raw"], COMMODITY_PATTERNS)
    df["market"] = _map_labels(df["market_raw"], MARKET_PATTERNS)
    unknown = df["commodity"].isna() | df["market"].isna()
    rep["rows_dropped_unrecognised_names"] = int(unknown.sum())
    df = df[~unknown]
    rep["clean_commodities"] = sorted(df["commodity"].unique().tolist())
    rep["clean_markets"] = sorted(df["market"].unique().tolist())

    unusable = df["modal_price"].isna() | (df["modal_price"] <= 0) | df["date"].isna()
    rep["rows_dropped_missing_price_or_date"] = int(unusable.sum())
    df = df[~unusable].copy()
    df["week"] = to_week_end(df["date"])

    keys = ["commodity", "market", "week"]
    ratio = df["modal_price"] / df.groupby(keys)["modal_price"].transform("median")
    typo = (ratio > 3) | (ratio < 1 / 3)
    rep["daily_typo_rows_removed"] = int(typo.sum())
    df = df[~typo]

    agg = df.groupby(keys).agg(
        modal=("modal_price", "median"),
        min_price=("min_price", "median"),
        max_price=("max_price", "median"),
        arrivals=("arrivals", _week_arrivals),
        n_obs=("modal_price", "size"),
    ).reset_index()

    if arrivals_raw is not None:
        arr = standardise_arrivals(arrivals_raw).drop_duplicates()
        arr["commodity"] = _map_labels(arr["commodity_raw"], COMMODITY_PATTERNS)
        arr["market"] = _map_labels(arr["market_raw"], MARKET_PATTERNS)
        arr = arr.dropna(subset=["date", "commodity", "market", "arrivals"])
        arr = arr[arr["arrivals"] > 0]
        arr["week"] = to_week_end(arr["date"])
        weekly_arr = (arr.groupby(keys, as_index=False)["arrivals"].sum())
        agg = agg.drop(columns="arrivals").merge(weekly_arr, on=keys, how="left")
        rep["arrival_rows_used"] = int(len(arr))

    panels, n_outliers, n_imputed, n_long_gap, n_cells = [], 0, 0, 0, 0
    for (crop, market), g in agg.groupby(["commodity", "market"]):
        g = g.set_index("week").sort_index()
        grid = pd.date_range(g.index.min(), g.index.max(), freq="W-SUN")
        g = g.reindex(grid)
        g.index.name = "week"
        n_cells += len(g)

        lp = np.log(g["modal"])
        med5 = lp.rolling(5, center=True, min_periods=3).median()
        outlier = ((lp - med5).abs() > np.log(2.5)).fillna(False)
        n_outliers += int(outlier.sum())
        g.loc[outlier, ["modal", "min_price", "max_price"]] = np.nan

        was_missing = g["modal"].isna()
        g["modal"] = _interp_short_gaps(g["modal"], max_gap_weeks, log=True)
        g["min_price"] = _interp_short_gaps(g["min_price"], max_gap_weeks)
        g["max_price"] = _interp_short_gaps(g["max_price"], max_gap_weeks)
        g["arrivals"] = _interp_short_gaps(g["arrivals"].where(g["arrivals"] > 0),
                                           max_gap_weeks, log=True)
        g["imputed"] = was_missing & g["modal"].notna()
        g["outlier_flag"] = outlier
        n_imputed += int(g["imputed"].sum())
        n_long_gap += int(g["modal"].isna().sum())

        g["crop"], g["market"] = crop, market
        g["state"] = MARKETS.get(market, "Unknown")
        g["series_id"] = f"{crop}|{market}"
        panels.append(g.reset_index())

    panel = pd.concat(panels, ignore_index=True)
    panel = panel[["series_id", "crop", "market", "state", "week", "modal", "min_price",
                   "max_price", "arrivals", "n_obs", "imputed", "outlier_flag"]]
    rep["series"] = int(panel["series_id"].nunique())
    rep["weekly_cells"] = int(n_cells)
    rep["weekly_outliers_flagged"] = int(n_outliers)
    rep["weeks_imputed_short_gaps"] = int(n_imputed)
    rep["weeks_left_missing_long_gaps"] = int(n_long_gap)
    rep["pct_weeks_missing_before_cleaning"] = round(
        100.0 * (rep["weeks_imputed_short_gaps"] + rep["weeks_left_missing_long_gaps"]
                 + rep["weekly_outliers_flagged"]) / max(n_cells, 1), 2)
    rep["date_range"] = [str(panel["week"].min().date()), str(panel["week"].max().date())]
    return panel, rep


def attach_exogenous(panel: pd.DataFrame, weather: pd.DataFrame | None = None,
                     news: pd.DataFrame | None = None) -> pd.DataFrame:
    out = panel.copy()
    if weather is not None:
        out = out.merge(weather[["state", "week", "rain_mm", "temp_c"]],
                        on=["state", "week"], how="left")
    if news is not None:
        out = out.merge(news[["crop", "week", "news_score"]], on=["crop", "week"], how="left")
    return out
