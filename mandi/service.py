"""Glue between the trained models and the app: one object that answers
"for this crop, mandi and quantity, should I sell now or wait?"."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .backtest import split_masks
from .config import ALPHA, ARTIFACTS, CALIBRATION_WEEKS, DEFAULT_RISK, HORIZONS, RISK_PROFILES
from .decision import Advice, HoldingCosts, advise
from .explain import group_contributions, plain_language, reference_values
from .features import make_xy
from .models import ConformalQuantileForecaster

ADVISOR_PATH = ARTIFACTS / "advisor.joblib"


class Advisor:
    def __init__(self, feat: pd.DataFrame, models: dict, refs: dict, meta: dict):
        self.feat, self.models, self.refs, self.meta = feat, models, refs, meta

    # ------------------------------------------------------------ training
    @classmethod
    def train(cls, feat: pd.DataFrame, horizons=HORIZONS, alpha=ALPHA,
              cal_weeks=CALIBRATION_WEEKS, data_source: str = "unknown") -> "Advisor":
        last_week = feat.loc[feat["lp"].notna(), "week"].max()
        models, refs = {}, {}
        for h in horizons:
            X, y, usable = make_xy(feat, h)
            fit_m, cal_m, _ = split_masks(feat, usable, h, last_week, cal_weeks)
            models[h] = ConformalQuantileForecaster(alpha).fit(X[fit_m], y[fit_m], X[cal_m], y[cal_m])
            refs[h] = reference_values(X[fit_m | cal_m])
        meta = {"last_week": last_week, "alpha": alpha, "horizons": list(horizons),
                "data_source": data_source,
                "series": sorted(feat["series_id"].unique().tolist())}
        return cls(feat, models, refs, meta)

    def save(self, path: Path = ADVISOR_PATH):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path = ADVISOR_PATH) -> "Advisor":
        return joblib.load(path)

    # ------------------------------------------------------------ queries
    @property
    def crops(self):
        return sorted(self.feat["crop"].astype(str).unique())

    def markets_for(self, crop: str):
        d = self.feat[self.feat["crop"].astype(str) == crop]
        return sorted(d["market"].astype(str).unique())

    def _latest_row(self, crop: str, market: str) -> pd.DataFrame:
        d = self.feat[(self.feat["crop"].astype(str) == crop) & (self.feat["market"].astype(str) == market)]
        d = d[d["lp"].notna() & d["ret_13"].notna()].sort_values("week")
        if d.empty:
            raise ValueError(f"No usable data for {crop} in {market}")
        return d.tail(1)

    def history(self, crop: str, market: str) -> pd.DataFrame:
        d = self.feat[(self.feat["crop"].astype(str) == crop) & (self.feat["market"].astype(str) == market)]
        return d.loc[d["modal"].notna(), ["week", "modal"]].sort_values("week")

    def advise(self, crop: str, market: str, quantity_qtl: float = 100.0,
               risk: str = DEFAULT_RISK, costs: HoldingCosts | None = None) -> dict:
        row = self._latest_row(crop, market)
        p_now = float(np.exp(row["lp"].iloc[0]))
        costs = costs or HoldingCosts.for_crop(crop)

        forecasts, Xrows = {}, {}
        for h in self.meta["horizons"]:
            X, _, _ = make_xy(row, h)
            q = self.models[h].predict(X).iloc[0]
            forecasts[h] = (float(q["med"]), float(q["lo"]), float(q["hi"]))
            Xrows[h] = X
        advice: Advice = advise(p_now, forecasts, costs, quantity_qtl, RISK_PROFILES[risk],
                                alpha=self.meta["alpha"])

        h_explain = advice.wait_weeks or max(self.meta["horizons"], key=lambda h: advice.options[h - 1].net_gain_per_qtl)
        contribs = group_contributions(self.models[h_explain], Xrows[h_explain], self.refs[h_explain])
        table = pd.DataFrame([{
            "Wait (weeks)": o.wait_weeks, "Expected price": o.expected_price,
            "Likely low": o.price_low, "Likely high": o.price_high,
            "Break-even price": o.breakeven_price, "Net gain / qtl": o.net_gain_per_qtl,
            "Chance of beating today": o.prob_beats_selling_now} for o in advice.options])
        return {"advice": advice, "forecast_table": table, "contributions": contribs,
                "explanation": plain_language(contribs, h_explain), "explained_horizon": h_explain,
                "as_of": row["week"].iloc[0], "history": self.history(crop, market),
                "data_source": self.meta["data_source"], "price_now": p_now}
