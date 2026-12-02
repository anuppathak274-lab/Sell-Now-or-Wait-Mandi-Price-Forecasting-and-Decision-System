#!/usr/bin/env python3
"""End-to-end pipeline: clean data -> features -> rolling backtest -> decision
simulation -> explainability -> trained advisor + figures + summary report.

    python run_pipeline.py                       # runs on SIMULATED data
    python run_pipeline.py --raw data/raw/agmarknet_*.csv \
                           --weather data/raw/weather.csv --news data/raw/news.csv
    python run_pipeline.py --quick               # faster, for a first check
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

from mandi import viz
from mandi.backtest import (diebold_mariano, error_slices, interval_metrics, point_metrics,
                            rolling_origin_backtest, split_masks)
from mandi.config import (ALPHA, DATA_PROCESSED, DATA_RAW, FIGURES, HORIZONS, REPORTS,
                          RETRAIN_EVERY_WEEKS, RISK_PROFILES, TEST_START)
from mandi.data_loader import (attach_exogenous, clean_prices, load_agmarknet_csv,
                               load_news_csv, load_weather_csv)
from mandi.decision import simulate_policies, summarise_policies
from mandi.explain import group_importance, permutation_importance_table
from mandi.features import build_features, make_xy
from mandi.models import make_gbm
from mandi.service import Advisor
from mandi.synthetic import write_synthetic_dataset


def md_table(df: pd.DataFrame, fmt: str = "{:,.2f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = [("-" if pd.isna(v) else fmt.format(v)) if isinstance(v, (float, np.floating)) else str(v)
                 for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def step(msg: str):
    print(f"\n[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", nargs="+", help="Agmarknet CSV export(s). Omit to use simulated data.")
    ap.add_argument("--arrivals", nargs="+", help="separate arrivals CSV(s), if arrivals are not in the price file")
    ap.add_argument("--weather", help="CSV: week|date, state, rain_mm, temp_c")
    ap.add_argument("--news", help="CSV: week|date, crop, news_score")
    ap.add_argument("--test-start", default=TEST_START)
    ap.add_argument("--step", type=int, default=RETRAIN_EVERY_WEEKS, help="weeks between model refits")
    ap.add_argument("--quick", action="store_true", help="fewer refits, for a fast first run")
    args = ap.parse_args(argv)
    if args.quick:
        args.step = 26

    for d in (DATA_PROCESSED, REPORTS, FIGURES):
        d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ 1. data
    step("1/6  Loading and cleaning data")
    if args.raw:
        source = "REAL (user-supplied Agmarknet export)"
        raw = load_agmarknet_csv(args.raw)
        arrivals_raw = load_agmarknet_csv(args.arrivals) if args.arrivals else None
        weather = load_weather_csv(args.weather) if args.weather else None
        news = load_news_csv(args.news) if args.news else None
    else:
        arrivals_raw = None
        source = "SIMULATED (no real data supplied; numbers are NOT findings about Indian mandis)"
        paths = write_synthetic_dataset(DATA_RAW)
        raw = load_agmarknet_csv([paths["prices"]])
        weather, news = load_weather_csv(paths["weather"]), load_news_csv(paths["news"])
    print("  DATA SOURCE:", source)

    panel, quality = clean_prices(raw, arrivals_raw=arrivals_raw)
    panel = attach_exogenous(panel, weather, news)
    quality["data_source"] = source
    panel.to_csv(DATA_PROCESSED / "panel_weekly.csv", index=False)
    (REPORTS / "data_quality.json").write_text(json.dumps(quality, indent=2))
    print(f"  {quality['raw_rows']:,} raw rows -> {len(panel):,} weekly rows, {quality['series']} series")

    # ------------------------------------------------------------ 2. features
    step("2/6  Building features")
    feat = build_features(panel)
    print(f"  {len(feat):,} rows, {feat.shape[1]} columns")

    # ------------------------------------------------------------ 3. backtest
    step("3/6  Rolling-origin backtest (this is the slow step)")
    pred = rolling_origin_backtest(feat, test_start=args.test_start, step_weeks=args.step)
    pred.to_csv(REPORTS / "backtest_predictions.csv", index=False)
    pm, im = point_metrics(pred), interval_metrics(pred)
    dm = pd.DataFrame([diebold_mariano(pred, "naive", "gbm_q50", h) for h in HORIZONS])
    slices = error_slices(pred)
    for name, df in [("metrics_point", pm), ("metrics_interval", im), ("dm_tests", dm), ("error_slices", slices)]:
        df.to_csv(REPORTS / f"{name}.csv", index=False)
    viz.save_fig(viz.mae_bars(pm), FIGURES / "mae_by_horizon.png")
    viz.save_fig(viz.coverage_chart(im, 1 - ALPHA), FIGURES / "interval_coverage.png")

    # ------------------------------------------------------------ 4. decisions
    step("4/6  Simulating the sell-or-wait advice on the backtest weeks")
    sim = simulate_policies(pred)
    overall, by_crop, calib = summarise_policies(sim)
    sim.to_csv(REPORTS / "policy_simulation.csv", index=False)
    overall.to_csv(REPORTS / "policy_summary.csv", index=False)
    by_crop.to_csv(REPORTS / "policy_by_crop.csv", index=False)
    calib.to_csv(REPORTS / "confidence_calibration.csv", index=False)
    sens = []
    for name, p_min in RISK_PROFILES.items():
        o, _, _ = summarise_policies(simulate_policies(pred, p_min=p_min))
        m = o[o["strategy"] == "model"].iloc[0]
        sens.append({"risk_profile": name, "required_confidence": p_min,
                     "share_of_lots_waited": m["share_of_lots_waited"],
                     "mean_gain_rs_per_qtl": m["mean_gain_rs_per_qtl"],
                     "pct_lots_worse_than_sell_now": m["pct_lots_worse_than_sell_now"],
                     "worst_5pct_gain_rs_per_qtl": m["worst_5pct_gain_rs_per_qtl"]})
    sens = pd.DataFrame(sens)
    sens.to_csv(REPORTS / "risk_sensitivity.csv", index=False)
    viz.save_fig(viz.money_chart(by_crop), FIGURES / "money_by_strategy.png")

    # ------------------------------------------------------------ 5. explain
    step("5/6  Explainability (permutation importance, horizon = 2 weeks)")
    X, y, usable = make_xy(feat, 2)
    cutoff = feat["week"].max() - pd.Timedelta(weeks=52)
    tr = usable & (feat["week"] <= cutoff - pd.Timedelta(weeks=2))
    te = usable & (feat["week"] > cutoff)
    gbm = make_gbm().fit(X[tr], y[tr])
    imp = permutation_importance_table(gbm, X[te], y[te])
    imp.to_csv(REPORTS / "feature_importance.csv", index=False)
    gimp = group_importance(imp)
    viz.save_fig(viz.importance_chart(gimp), FIGURES / "feature_group_importance.png")

    # ------------------------------------------------------------ 6. advisor
    step("6/6  Training the final advisor and rendering an example")
    advisor = Advisor.train(feat, data_source=source)
    advisor.save()
    ex_crop = "Onion" if "Onion" in advisor.crops else advisor.crops[0]
    ex_market = advisor.markets_for(ex_crop)[0]
    res = advisor.advise(ex_crop, ex_market, 100)
    viz.save_fig(viz.fan_chart(res["history"], res["advice"], res["as_of"],
                               f"{ex_crop}, {ex_market}: {res['advice'].action}"
                               + (f" ({res['advice'].wait_weeks} wk)" if res["advice"].wait_weeks else "")),
                 FIGURES / "example_advice.png")
    viz.save_fig(viz.contribution_chart(res["contributions"], res["explained_horizon"]),
                 FIGURES / "example_why.png")

    write_summary(source, quality, pm, im, dm, slices, overall, by_crop, calib, sens, gimp, res, args)
    step(f"Done. Open {REPORTS / 'summary.md'}; run the app with: streamlit run app/streamlit_app.py")


def write_summary(source, quality, pm, im, dm, slices, overall, by_crop, calib, sens, gimp, res, args):
    g = pm[pm["model"] == "gbm_q50"].set_index("h")
    r = pm[pm["model"] == "ridge"].set_index("h")
    s = pm[pm["model"] == "naive"].set_index("h")
    ptab = pm[pm["model"].isin(["naive", "seasonal_naive", "ridge", "gbm_q50"])][
        ["h", "model", "MAE_rs_per_qtl", "MAPE_pct", "direction_accuracy", "skill_vs_naive"]].round(3)
    ov = overall[["label", "share_of_lots_waited", "mean_gain_rs_per_qtl", "mean_gain_pct_of_price",
                  "pct_lots_better_than_sell_now", "pct_lots_worse_than_sell_now", "worst_5pct_gain_rs_per_qtl"]]
    a = res["advice"]
    lines = [
        "# Run summary (auto-generated)",
        "",
        f"> **DATA SOURCE: {source}**",
        "",
        f"Backtest start {args.test_start}, models refit every {args.step} weeks, "
        f"{int(pm['h'].nunique())} horizons, {int(overall['n_lots'].iloc[0]):,} simulated lots.",
        "",
        "## Data quality",
        f"- {quality['raw_rows']:,} raw rows; {quality['raw_distinct_commodity_labels']} commodity spellings and "
        f"{quality['raw_distinct_market_labels']} market spellings merged into "
        f"{len(quality['clean_commodities'])} crops and {len(quality['clean_markets'])} mandis.",
        f"- Removed {quality['duplicate_rows_removed']:,} duplicates, {quality['daily_typo_rows_removed']:,} typo prices "
        f"(3x off the week's median) and {quality['rows_dropped_missing_price_or_date']:,} rows with no usable price/date.",
        f"- {quality['weeks_imputed_short_gaps']:,} short gaps (<= 3 weeks) interpolated; "
        f"{quality['weeks_left_missing_long_gaps']:,} longer gaps left missing.",
        "",
        "## Forecast accuracy (rolling-origin backtest)",
        md_table(ptab, "{:,.3f}"),
        "",
        f"- Gradient boosting beats the naive 'no change' forecast by "
        f"{', '.join(f'{100 * g.loc[h, 'skill_vs_naive']:.0f}% (h={h})' for h in HORIZONS)} in MAE.",
        f"- Diebold-Mariano p-values vs naive: "
        f"{', '.join(f'h={int(x.h)}: {x.p_value:.3g}' for x in dm.itertuples())}.",
        f"- Ridge (linear) MAE is within {100 * abs(r['MAE_rs_per_qtl'].mean() / g['MAE_rs_per_qtl'].mean() - 1):.0f}% of "
        f"gradient boosting on average. If that gap is small on your data too, say so: it means the extra "
        f"model complexity buys little there.",
        "",
        "## Prediction intervals",
        md_table(im.round(3), "{:,.3f}"),
        "",
        "## Sell-or-wait advice replayed on the backtest weeks",
        "Gains are Rs per quintal versus selling that same week, using actual later prices and the "
        "storage / spoilage / interest assumptions in `mandi/config.py`.",
        "",
        md_table(ov, "{:,.2f}"),
        "",
        "Confidence labels, WAIT advices only:",
        md_table(calib.round(3), "{:,.3f}") if len(calib) else "(no WAIT advice issued)",
        "",
        "Sensitivity to the farmer's risk setting:",
        md_table(sens.round(3), "{:,.3f}"),
        "",
        "## Where the model is weaker",
        md_table(slices.round(4), "{:,.4f}"),
        "",
        "## What the model relies on (permutation importance, 2-week horizon)",
        md_table(gimp.round(5), "{:,.5f}"),
        "Values near zero or below mean scrambling that group did not hurt accuracy, i.e. the model "
        "found no reliable signal there. Correlated features share credit, so read groups, not single columns.",
        "",
        "## Example advice",
        f"{a.action}" + (f" ({a.wait_weeks} weeks)" if a.wait_weeks else "") + f", confidence {a.confidence}. {a.reason}",
        "",
        "## Read this before quoting any number",
        "- If the data source above says SIMULATED, none of these figures describe real mandis. "
        "Re-run with `--raw` on real Agmarknet data before putting numbers in a report.",
        "- Storage, spoilage and interest values are illustrative defaults, not sourced estimates.",
        "- Each backtest week is treated as an independent lot; real farmers sell once per harvest, "
        "and large sales move mandi prices.",
    ]
    (REPORTS / "summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
