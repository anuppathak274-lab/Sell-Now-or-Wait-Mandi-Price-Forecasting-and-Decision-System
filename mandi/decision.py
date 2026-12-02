"""Decision layer: turns a probabilistic price forecast into SELL NOW / WAIT.

For each waiting period h (1..4 weeks) it asks:

    expected price in h weeks x (1 - spoilage)^h  -  storage cost  -  interest
    versus the price offered today.

and estimates the probability that waiting beats selling now, from the
conformal prediction interval (treated as a normal band on the log return).
It says WAIT only if the expected gain is big enough AND that probability clears
the farmer's risk threshold. Otherwise: SELL NOW.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm

from .config import (ALPHA, HORIZONS, INTEREST_RATE_ANNUAL, MIN_GAIN_PCT, RISK_PROFILES,
                     DEFAULT_RISK, STORAGE)


@dataclass(frozen=True)
class HoldingCosts:
    spoilage_pct_per_week: float
    storage_rs_per_qtl_per_week: float
    interest_annual: float = INTEREST_RATE_ANNUAL

    @classmethod
    def for_crop(cls, crop: str) -> "HoldingCosts":
        return cls(**STORAGE[crop])


def holding_cost(p_now: float, h: int, c: HoldingCosts) -> float:
    """Rs/quintal paid for storing h weeks, plus interest on the sale money not received."""
    return c.storage_rs_per_qtl_per_week * h + p_now * ((1 + c.interest_annual) ** (h / 52.0) - 1)


def net_gain(p_future: float, p_now: float, h: int, c: HoldingCosts) -> float:
    """Rs/quintal earned by selling at p_future after h weeks instead of p_now today."""
    keep = (1 - c.spoilage_pct_per_week / 100.0) ** h
    return p_future * keep - holding_cost(p_now, h, c) - p_now


def breakeven_price(p_now: float, h: int, c: HoldingCosts) -> float:
    keep = (1 - c.spoilage_pct_per_week / 100.0) ** h
    return (p_now + holding_cost(p_now, h, c)) / keep


def confidence_label(prob: float) -> str:
    return "High" if prob >= 0.75 else "Medium" if prob >= 0.60 else "Low"


@dataclass
class Option:
    wait_weeks: int
    expected_price: float
    price_low: float
    price_high: float
    breakeven_price: float
    net_gain_per_qtl: float
    net_gain_pct: float
    worst_case_gain_per_qtl: float
    prob_beats_selling_now: float


@dataclass
class Advice:
    action: str                      # "SELL NOW" or "WAIT"
    wait_weeks: int                  # 0 when selling now
    confidence_prob: float
    confidence: str                  # High / Medium / Low
    price_now: float
    expected_gain_per_qtl: float
    expected_gain_total: float
    quantity_qtl: float
    reason: str
    options: list = field(default_factory=list)

    def to_dict(self):
        d = asdict(self)
        return d


def advise(p_now: float, forecasts: dict, costs: HoldingCosts, quantity_qtl: float = 100.0,
           p_min: float = RISK_PROFILES[DEFAULT_RISK], min_gain_pct: float = MIN_GAIN_PCT,
           alpha: float = ALPHA) -> Advice:
    """forecasts: {h: (median, low, high)} of the h-week log return."""
    z = norm.ppf(1 - alpha / 2)
    options = []
    for h, (mu, lo, hi) in sorted(forecasts.items()):
        sigma = max((hi - lo) / (2 * z), 1e-4)
        p_star = breakeven_price(p_now, h, costs)
        prob = 1 - norm.cdf((np.log(p_star / p_now) - mu) / sigma)
        keep = (1 - costs.spoilage_pct_per_week / 100.0) ** h
        gain = net_gain(p_now * np.exp(mu), p_now, h, costs)
        options.append(Option(
            wait_weeks=h, expected_price=p_now * np.exp(mu),
            price_low=p_now * np.exp(lo), price_high=p_now * np.exp(hi),
            breakeven_price=p_star, net_gain_per_qtl=gain, net_gain_pct=gain / p_now,
            worst_case_gain_per_qtl=net_gain(p_now * np.exp(lo), p_now, h, costs),
            prob_beats_selling_now=float(prob)))

    ok = [o for o in options if o.net_gain_pct >= min_gain_pct and o.prob_beats_selling_now >= p_min]
    if ok:
        best = max(ok, key=lambda o: o.net_gain_per_qtl)
        reason = (f"Expected price in {best.wait_weeks} week(s): Rs {best.expected_price:,.0f}/qtl "
                  f"(likely range Rs {best.price_low:,.0f} to {best.price_high:,.0f}). After spoilage, storage "
                  f"and interest, waiting is expected to earn Rs {best.net_gain_per_qtl:,.0f}/qtl more than "
                  f"selling today, with a {best.prob_beats_selling_now:.0%} chance of beating today's price.")
        return Advice("WAIT", best.wait_weeks, best.prob_beats_selling_now,
                      confidence_label(best.prob_beats_selling_now), p_now, best.net_gain_per_qtl,
                      best.net_gain_per_qtl * quantity_qtl, quantity_qtl, reason, options)

    top = max(options, key=lambda o: o.net_gain_per_qtl)
    conf = 1 - max(o.prob_beats_selling_now for o in options)
    if top.net_gain_per_qtl <= 0:
        reason = (f"Waiting is not expected to pay. After spoilage, storage and interest, even the best option "
                  f"(wait {top.wait_weeks} week(s)) is expected to leave you Rs {abs(top.net_gain_per_qtl):,.0f}/qtl "
                  f"worse off than selling today.")
    else:
        reason = (f"No waiting period clears the bar of at least {min_gain_pct:.0%} extra with {p_min:.0%} "
                  f"confidence. The best candidate (wait {top.wait_weeks} week(s)) is expected to add "
                  f"Rs {top.net_gain_per_qtl:,.0f}/qtl, but has only a {top.prob_beats_selling_now:.0%} "
                  f"chance of beating today's price.")
    return Advice("SELL NOW", 0, conf, confidence_label(conf), p_now, 0.0, 0.0, quantity_qtl, reason, options)


# ------------------------------------------------------------ simulation
def simulate_policies(pred: pd.DataFrame, horizons=HORIZONS, p_min: float = RISK_PROFILES[DEFAULT_RISK],
                      min_gain_pct: float = MIN_GAIN_PCT, alpha: float = ALPHA) -> pd.DataFrame:
    """Replay every backtest week as a farmer with one lot to sell.

    Gains are Rs/quintal relative to selling that same week, using the ACTUAL
    price h weeks later and the same spoilage/storage/interest costs for every
    strategy that waits.
    """
    wide = pred.pivot_table(index=["series_id", "crop", "market", "week", "lp"], columns="h",
                            values=["q_lo", "q_med", "q_hi", "y_true"]).dropna()
    rows = []
    for (sid, crop, market, week, lp), r in wide.iterrows():
        p_now, c = float(np.exp(lp)), HoldingCosts.for_crop(crop)
        fc = {h: (r[("q_med", h)], r[("q_lo", h)], r[("q_hi", h)]) for h in horizons}
        adv = advise(p_now, fc, c, 1.0, p_min, min_gain_pct, alpha)
        real = {h: net_gain(p_now * np.exp(r[("y_true", h)]), p_now, h, c) for h in horizons}

        # ablation: same forecasts but ignore uncertainty (point rule)
        top = max(adv.options, key=lambda o: o.net_gain_per_qtl)
        point_h = top.wait_weeks if top.net_gain_pct >= min_gain_pct else 0
        best_real_h = max(real, key=real.get)
        rows.append({
            "series_id": sid, "crop": crop, "market": market, "week": week, "price_now": p_now,
            "action": adv.action, "wait_weeks": adv.wait_weeks, "confidence": adv.confidence,
            "prob": adv.confidence_prob,
            "gain_model": real[adv.wait_weeks] if adv.wait_weeks else 0.0,
            "gain_point_rule": real[point_h] if point_h else 0.0,
            "gain_always_wait_2w": real[2] if 2 in real else np.nan,
            "gain_oracle": max(0.0, real[best_real_h]),
            "waited_model": adv.action == "WAIT", "waited_point_rule": point_h > 0,
        })
    return pd.DataFrame(rows)


STRATEGIES = {
    "model": ("Follow the advice (with uncertainty)", "gain_model", "waited_model"),
    "point_rule": ("Same forecast, ignore uncertainty", "gain_point_rule", "waited_point_rule"),
    "always_wait_2w": ("Always wait 2 weeks", "gain_always_wait_2w", None),
    "oracle": ("Perfect hindsight (upper bound)", "gain_oracle", None),
}


def summarise_policies(sim: pd.DataFrame, lot_qtl: float = 100.0):
    """Returns (overall table, per-crop table, confidence-calibration table)."""
    def row(df, key):
        label, gcol, wcol = STRATEGIES[key]
        g = df[gcol]
        waited = df[wcol].mean() if wcol else (1.0 if key == "always_wait_2w" else (g > 0).mean())
        return {"strategy": key, "label": label, "n_lots": len(df),
                "share_of_lots_waited": waited,
                "mean_gain_rs_per_qtl": g.mean(),
                "mean_gain_pct_of_price": 100 * (g / df["price_now"]).mean(),
                "mean_gain_rs_per_100qtl_lot": g.mean() * lot_qtl,
                "pct_lots_better_than_sell_now": 100 * (g > 0).mean(),
                "pct_lots_worse_than_sell_now": 100 * (g < 0).mean(),
                "worst_5pct_gain_rs_per_qtl": g.quantile(0.05)}

    overall = pd.DataFrame([row(sim, k) for k in STRATEGIES])
    by_crop = pd.DataFrame([{**row(g, k), "crop": crop} for crop, g in sim.groupby("crop") for k in STRATEGIES])
    waited = sim[sim["action"] == "WAIT"]
    calib = (waited.groupby("confidence")
             .agg(n_wait_advices=("gain_model", "size"), mean_gain_rs_per_qtl=("gain_model", "mean"),
                  win_rate=("gain_model", lambda s: (s > 0).mean()))
             .reindex(["High", "Medium", "Low"]).dropna(how="all").reset_index())
    return overall, by_crop, calib
