"""Run with:  python tests/test_core.py   (or pytest, if installed)."""
import sys
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from mandi import viz
from mandi.backtest import split_masks
from mandi.config import CALIBRATION_WEEKS, HORIZONS
from mandi.data_loader import attach_exogenous, clean_prices
from mandi.decision import HoldingCosts, advise, breakeven_price, net_gain
from mandi.features import BASE_FEATURES, build_features, make_xy
from mandi.models import ConformalQuantileForecaster
from mandi.news import headline_score
from mandi.service import Advisor
from mandi.synthetic import make_raw_agmarknet, simulate_truth

_CACHE = {}


def _data():
    if "panel" not in _CACHE:
        truth, weather, news, _ = simulate_truth(seed=3, start="2020-01-05", end="2025-12-28")
        raw = make_raw_agmarknet(truth, seed=5)
        panel, rep = clean_prices(raw)
        _CACHE.update(raw=raw, rep=rep, panel=attach_exogenous(panel, weather, news))
    return _CACHE["raw"], _CACHE["rep"], _CACHE["panel"]


def test_cleaning_merges_names_and_removes_typos():
    raw, rep, panel = _data()
    assert raw["Commodity"].nunique() > 3 and raw["Market"].nunique() > 5
    assert sorted(rep["clean_commodities"]) == ["Onion", "Potato", "Tomato"]
    assert len(rep["clean_markets"]) == 5 and rep["series"] == 15
    assert rep["duplicate_rows_removed"] > 0 and rep["daily_typo_rows_removed"] > 0
    assert panel["modal"].max() / panel["modal"].min() < 30, "typo prices survived cleaning"
    assert panel.groupby("series_id")["week"].apply(lambda s: s.is_monotonic_increasing).all()


def test_separate_arrivals_file_is_merged():
    raw, _, panel = _data()
    prices_only = raw.drop(columns="Arrivals_Tonnes")
    arrivals_only = raw[["Market", "Commodity", "Arrival_Date", "Arrivals_Tonnes"]]
    p2, rep2 = clean_prices(prices_only, arrivals_raw=arrivals_only)
    assert rep2["arrival_rows_used"] > 0
    m = panel.merge(p2, on=["series_id", "week"], suffixes=("_a", "_b"))
    ok = m["arrivals_a"].notna() & m["arrivals_b"].notna()
    assert ok.sum() > 1000
    # Same weekly total in most weeks; they differ only where a day lost its price row (dropped as a
    # typo/missing) or its quantity, which the two routes treat slightly differently.
    ratio = m.loc[ok, "arrivals_b"] / m.loc[ok, "arrivals_a"]
    assert (ratio.sub(1).abs() < 0.01).mean() > 0.6
    assert np.corrcoef(np.log(m.loc[ok, "arrivals_a"]), np.log(m.loc[ok, "arrivals_b"]))[0, 1] > 0.8


def test_features_never_look_ahead():
    _, _, panel = _data()
    cutoff = pd.Timestamp("2024-06-30")
    base = build_features(panel)
    altered = panel.copy()
    later = altered["week"] > cutoff
    for col in ("modal", "min_price", "max_price", "arrivals", "rain_mm", "news_score"):
        altered.loc[later, col] = altered.loc[later, col] * 3.0   # rewrite the future
    new = build_features(altered)
    cols = [c for c in BASE_FEATURES if c not in ("crop", "market")] + [f"seas_ret_h{h}" for h in HORIZONS]
    past = base["week"] <= cutoff
    a, b = base.loc[past, cols].to_numpy(float), new.loc[past, cols].to_numpy(float)
    assert np.allclose(a, b, equal_nan=True), "a feature at week t changed when only the future changed"


def test_backtest_splits_respect_the_retraining_date():
    _, _, panel = _data()
    feat = build_features(panel)
    origin = pd.Timestamp("2024-03-31")
    for h in HORIZONS:
        _, _, usable = make_xy(feat, h)
        fit, cal, _ = split_masks(feat, usable, h, origin, CALIBRATION_WEEKS)
        used = fit | cal
        assert feat.loc[used, "week"].max() + pd.Timedelta(weeks=h) <= origin
        assert not (fit & cal).any()
        assert feat.loc[fit, "week"].max() < feat.loc[cal, "week"].min()


def test_conformal_intervals_cover_close_to_nominal():
    rng = np.random.default_rng(0)
    n = 4000
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = 0.5 * X["a"] + (0.2 + 0.2 * X["b"].abs()) * rng.normal(size=n)     # noise grows with |b|
    tr, ca, te = slice(0, 2000), slice(2000, 3000), slice(3000, n)
    m = ConformalQuantileForecaster(alpha=0.2).fit(X[tr], y[tr], X[ca], y[ca])
    q = m.predict(X[te])
    cover = ((y[te] >= q["lo"]) & (y[te] <= q["hi"])).mean()
    assert 0.74 <= cover <= 0.86, f"coverage {cover:.3f}"
    assert (q["lo"] <= q["med"]).all() and (q["med"] <= q["hi"]).all()


def test_decision_rules():
    onion, tomato = HoldingCosts.for_crop("Onion"), HoldingCosts.for_crop("Tomato")
    p = 2000.0
    # strong, confident rise for a durable crop -> wait
    strong = {h: (0.04 * h, 0.04 * h - 0.04, 0.04 * h + 0.04) for h in HORIZONS}
    a = advise(p, strong, onion, 100)
    assert a.action == "WAIT" and a.wait_weeks >= 1 and a.expected_gain_total > 0
    # same forecast for a highly perishable crop is eaten by spoilage -> sell
    assert advise(p, {h: (0.01 * h, -0.05, 0.05 + 0.01 * h) for h in HORIZONS}, tomato, 100).action == "SELL NOW"
    # attractive median but a huge range -> not confident enough -> sell
    wide = {h: (0.10, -0.40, 0.60) for h in HORIZONS}
    assert advise(p, wide, onion, 100).action == "SELL NOW"
    # break-even price really is break-even
    for h in HORIZONS:
        assert abs(net_gain(breakeven_price(p, h, onion), p, h, onion)) < 1e-6
    # a more cautious farmer never waits when a risk-taker would not
    risky = advise(p, strong, onion, 100, p_min=0.55)
    careful = advise(p, strong, onion, 100, p_min=0.95)
    assert not (careful.action == "WAIT" and risky.action == "SELL NOW")


def test_news_scorer_direction():
    assert headline_score("Govt imposes export ban on onion amid glut") < 0
    assert headline_score("Heavy rain and flood damage tomato crop, prices surge") > 0
    assert headline_score("Cricket final tonight") == 0


def test_advisor_end_to_end():
    _, _, panel = _data()
    feat = build_features(panel)
    adv = Advisor.train(feat, data_source="SIMULATED (test)")
    res = adv.advise("Onion", "Lasalgaon", 50, "Balanced")
    a = res["advice"]
    assert a.action in ("WAIT", "SELL NOW") and len(a.options) == len(HORIZONS)
    assert all(0 <= o.prob_beats_selling_now <= 1 for o in a.options)
    assert all(o.price_low <= o.expected_price <= o.price_high for o in a.options)
    assert res["explanation"] and len(res["forecast_table"]) == len(HORIZONS)
    import matplotlib.pyplot as plt
    fig = viz.fan_chart(res["history"], a, res["as_of"], "test")
    fig2 = viz.contribution_chart(res["contributions"], res["explained_horizon"])
    plt.close(fig)
    plt.close(fig2)


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS  {name}")
            except Exception:
                failed += 1
                print(f"FAIL  {name}")
                traceback.print_exc()
    print(f"\n{'ALL TESTS PASSED' if not failed else str(failed) + ' TEST(S) FAILED'}")
    sys.exit(1 if failed else 0)
