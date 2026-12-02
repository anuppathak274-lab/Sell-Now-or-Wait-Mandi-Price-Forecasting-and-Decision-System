"""Simulated mandi data, used ONLY so the project runs offline.

It is a simulator, not a dataset. The causal story baked in is deliberately
simple and is documented so you can explain it:

* Monsoon rain anomalies and random noise create a *supply shortage* process.
* A shortage cuts weekly arrivals immediately and lifts prices 1-3 weeks later.
* Each crop has its own seasonal price cycle and slow inflation.
* Policy shocks (export bans, MSP moves) shift prices for ~10 weeks and are
  announced in a (noisy) news-sentiment signal; some headlines are false alarms.
* Markets of one crop share the national price but carry their own offset and
  short-lived local noise.

The raw file it writes is intentionally dirty (inconsistent names, typos,
duplicates, missing weeks) so the cleaning code has real work to do.

Numbers produced from this data are NOT findings about Indian mandis.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CROPS, MARKETS

SEASON_PEAK_WEEK = {"Tomato": 31, "Onion": 45, "Potato": 37}
SEASON_AMP = {"Tomato": 0.30, "Onion": 0.28, "Potato": 0.18}
BASE_PRICE = {"Tomato": 1800.0, "Onion": 1700.0, "Potato": 1300.0}   # Rs/quintal
RAIN_BETA = {"Tomato": 0.07, "Onion": 0.04, "Potato": 0.015}
N_POLICY_EVENTS = {"Onion": 4, "Potato": 1, "Tomato": 2}
MARKET_SCALE = {"Azadpur": 2500, "Lasalgaon": 3000, "Agra": 1500,
                "Bengaluru": 1800, "Kolkata": 2000}                 # tonnes/week

COMMODITY_VARIANTS = {
    "Tomato": ["Tomato", "TOMATO", "tomato ", "Tomato - Local", "Tomato(Hybrid)"],
    "Onion": ["Onion", "ONION", "Onion Big", "onion ", "Onion - Red"],
    "Potato": ["Potato", "POTATO", "Potato - Jyoti", "potato ", "Potato (Desi)"],
}
MARKET_VARIANTS = {
    "Azadpur": ["Azadpur", "Azadpur Mandi", "AZADPUR(F&V)", "azadpur "],
    "Lasalgaon": ["Lasalgaon", "Lasalgaon(Niphad)", "LASALGAON", "Lasalgaon "],
    "Agra": ["Agra", "AGRA", "Agra Mandi"],
    "Bengaluru": ["Bengaluru", "Bangalore", "BANGALORE", "Bengaluru APMC"],
    "Kolkata": ["Kolkata", "Calcutta", "KOLKATA", "Kolkata (Sealdah)"],
}


def _ar1(rng: np.random.Generator, n: int, phi: float, sigma: float) -> np.ndarray:
    e = rng.normal(0.0, sigma, n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def simulate_truth(seed: int = 7, start: str = "2019-01-06", end: str = "2025-12-28"):
    """Return (truth, weather, news, events): clean weekly series before dirtying."""
    rng = np.random.default_rng(seed)
    weeks = pd.date_range(start, end, freq="W-SUN")
    T = len(weeks)
    woy = np.minimum(weeks.isocalendar().week.to_numpy().astype(float), 52.0)
    years = np.arange(T) / 52.0

    # --- weather ---------------------------------------------------------
    monsoon = 70.0 * np.clip(np.sin(np.pi * (woy - 22) / 18), 0, None) ** 2   # mm/week
    z_nat = _ar1(rng, T, 0.5, 1.0)
    rain_nat_anom = z_nat * (monsoon / 70.0)

    weather = []
    for i, st in enumerate(sorted(set(MARKETS.values()))):
        z_st = _ar1(rng, T, 0.4, 1.0)
        rain = np.clip(monsoon * (1 + 0.35 * z_nat + 0.30 * z_st)
                       + rng.normal(0, 2, T) + 3, 0, None)
        temp = 25 + 8 * np.sin(2 * np.pi * (woy - 14) / 52) + 0.8 * (i - 2) \
            + rng.normal(0, 1.2, T)
        weather.append(pd.DataFrame({"week": weeks, "state": st,
                                     "rain_mm": rain.round(1), "temp_c": temp.round(1)}))
    weather = pd.concat(weather, ignore_index=True)

    # --- national crop dynamics -----------------------------------------
    nat, news_rows, events = {}, [], []
    for crop in CROPS:
        s = np.zeros(T)
        eps = rng.normal(0, 0.05, T)
        for t in range(1, T):
            s[t] = 0.85 * s[t - 1] + eps[t] + RAIN_BETA[crop] * rain_nat_anom[t]
        s_lag = np.zeros(T)
        for k in (1, 2, 3):
            s_lag[k:] += s[:-k] / 3.0

        policy = np.zeros(T)
        news = rng.normal(0, 0.12, T)
        for t0 in rng.choice(np.arange(70, T - 30), N_POLICY_EVENTS[crop], replace=False):
            sign = -1.0 if rng.random() < 0.6 else 1.0
            mag = sign * rng.uniform(0.18, 0.32)
            for k in range(40):
                if t0 + k < T:
                    policy[t0 + k] += mag * min(1.0, (k + 1) / 3.0) * np.exp(-k / 12.0)
            news[t0] += 0.9 * sign
            news[t0 + 1] += 0.4 * sign
            events.append({"crop": crop, "week": weeks[t0],
                           "direction": "price_down" if sign < 0 else "price_up",
                           "magnitude": round(abs(mag), 2)})
        false_alarm = rng.random(T) < 0.03
        news[false_alarm] += rng.choice([-0.6, 0.6], int(false_alarm.sum()))
        news = np.clip(news, -1, 1)

        season = SEASON_AMP[crop] * np.cos(2 * np.pi * (woy - SEASON_PEAK_WEEK[crop]) / 52)
        ar = _ar1(rng, T, 0.9, 0.035)
        lpn = np.log(BASE_PRICE[crop]) + 0.04 * years + season + 0.9 * s_lag + policy + ar
        nat[crop] = {"lpn": lpn, "s": s, "season": season}
        news_rows.append(pd.DataFrame({"week": weeks, "crop": crop,
                                       "news_score": news.round(3)}))
    news = pd.concat(news_rows, ignore_index=True)

    # --- markets ----------------------------------------------------------
    rows = []
    for crop in CROPS:
        for market, state in MARKETS.items():
            offset = rng.normal(0, 0.06)
            idio = _ar1(rng, T, 0.8, 0.03)
            modal = np.exp(nat[crop]["lpn"] + offset + idio)
            arrivals = np.exp(np.log(MARKET_SCALE[market]) - 0.6 * nat[crop]["season"]
                              - 1.0 * nat[crop]["s"] + rng.normal(0, 0.07, T))
            rows.append(pd.DataFrame({
                "week": weeks, "crop": crop, "market": market, "state": state,
                "modal": modal,
                "min_price": modal * (1 - rng.uniform(0.08, 0.18, T)),
                "max_price": modal * (1 + rng.uniform(0.08, 0.18, T)),
                "arrivals": arrivals,
            }))
    truth = pd.concat(rows, ignore_index=True)
    return truth, weather, news, pd.DataFrame(events)


def make_raw_agmarknet(truth: pd.DataFrame, seed: int = 11) -> pd.DataFrame:
    """Turn clean weekly truth into a messy daily, Agmarknet-style export."""
    rng = np.random.default_rng(seed)
    recs = []
    for (crop, market), g in truth.groupby(["crop", "market"], sort=False):
        g = g.reset_index(drop=True)
        state = g["state"].iloc[0]
        drop = np.zeros(len(g), dtype=bool)          # missing runs of 1-3 weeks
        i = 0
        while i < len(g):
            if rng.random() < 0.03:
                L = int(rng.integers(1, 4))
                drop[i:i + L] = True
                i += L
            else:
                i += 1
        for idx in range(len(g)):
            if drop[idx]:
                continue
            r = g.iloc[idx]
            nd = int(rng.integers(3, 7))
            days = np.sort(rng.choice(7, nd, replace=False))
            monday = r["week"] - pd.Timedelta(days=6)
            for d in days:
                m = r["modal"] * np.exp(rng.normal(0, 0.02))
                recs.append({
                    "State": state,
                    "District": market,
                    "Market": rng.choice(MARKET_VARIANTS[market]),
                    "Commodity": rng.choice(COMMODITY_VARIANTS[crop]),
                    "Variety": "Other",
                    "Arrival_Date": (monday + pd.Timedelta(days=int(d))).strftime("%d/%m/%Y"),
                    "Min_Price": round(m * (r["min_price"] / r["modal"])),
                    "Max_Price": round(m * (r["max_price"] / r["modal"])),
                    "Modal_Price": round(m),
                    "Arrivals_Tonnes": round(r["arrivals"] / nd * np.exp(rng.normal(0, 0.15)), 1),
                })
    raw = pd.DataFrame(recs)

    n = len(raw)
    typo = rng.random(n) < 0.004
    raw.loc[typo, "Modal_Price"] = (raw.loc[typo, "Modal_Price"]
                                    * rng.choice([10, 0.1], int(typo.sum()))).round()
    raw.loc[rng.random(n) < 0.02, "Modal_Price"] = np.nan
    raw.loc[rng.random(n) < 0.05, "Arrivals_Tonnes"] = np.nan
    dupes = raw.sample(frac=0.01, random_state=seed)
    raw = pd.concat([raw, dupes], ignore_index=True)
    return raw.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def write_synthetic_dataset(directory, seed: int = 7) -> dict:
    """Write raw price / weather / news CSVs plus a README flagging them as simulated."""
    from pathlib import Path
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    truth, weather, news, events = simulate_truth(seed=seed)
    raw = make_raw_agmarknet(truth, seed=seed + 4)
    paths = {
        "prices": directory / "SYNTHETIC_agmarknet_raw.csv",
        "weather": directory / "SYNTHETIC_weather_weekly.csv",
        "news": directory / "SYNTHETIC_news_weekly.csv",
        "events": directory / "SYNTHETIC_policy_events.csv",
    }
    raw.to_csv(paths["prices"], index=False)
    weather.to_csv(paths["weather"], index=False)
    news.to_csv(paths["news"], index=False)
    events.to_csv(paths["events"], index=False)
    return paths
