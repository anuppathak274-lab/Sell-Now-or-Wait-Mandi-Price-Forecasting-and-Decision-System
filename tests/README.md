# Sell Now or Wait? Mandi price forecasting and decision system

> Predicts crop prices 1 to 4 weeks ahead for Indian mandis, gives a range you can trust, and turns it into
> **"sell today" or "wait N weeks"** after counting spoilage, storage and interest.

**Read this first.** This folder was built without access to real Agmarknet data, so it ships with a
**simulator** that produces a deliberately messy, Agmarknet-style dataset. Everything runs end to end on it,
but **no number produced from simulated data is a finding about real mandis.** Before you submit, run the
pipeline on real data (`docs/DATA_SOURCES.md`, about an afternoon of work) and quote only those results.

## Quick start

```bash
pip install -r requirements.txt
python tests/test_core.py            # 8 tests, ~15 s
python run_pipeline.py               # simulated data, ~2 min  (add --quick for ~1 min)
streamlit run app/streamlit_app.py   # the farmer-facing app
```

Everything the run produces lands in `reports/` (start with `reports/summary.md`) and `reports/figures/`.

## What is inside

```
run_pipeline.py        one command: clean -> features -> backtest -> decisions -> explain -> train
mandi/
  config.py            every tunable number (crops, markets, horizons, storage costs, risk levels)
  synthetic.py         the simulator (documented causal story) + dirty Agmarknet-style export
  data_loader.py       column mapping, name merging, typo/outlier handling, gap filling, weekly panel
  news.py              transparent headline scorer (NLP baseline), weekly news signal
  features.py          leakage-safe features + targets (h-week log return)
  models.py            naive, seasonal naive, ridge, gradient boosting, conformal quantile forecaster
  backtest.py          rolling-origin backtest, metrics, Diebold-Mariano test, error slices
  decision.py          sell-or-wait engine + replay of the advice on past weeks
  explain.py           permutation importance (global) and signal-family attribution (per advice)
  service.py           the Advisor object used by the app
  viz.py               charts
app/streamlit_app.py   crop / mandi / quantity / risk -> recommendation, chart, reasons, scorecard
tests/test_core.py     leakage, cleaning, coverage, decision-rule and end-to-end tests
docs/                  DATA_SOURCES, VIVA_GUIDE, REPORT_TEMPLATE, PLAN
extras/                SHAP + LightGBM example (not run here, see note inside)
```

## How it works

1. **Clean.** Many spellings of crops and mandis are merged, duplicates and typo prices (3x off the week's
   median) removed, daily rows rolled into a weekly panel, short gaps (up to 3 weeks) interpolated, longer
   gaps left missing. A data-quality report is written to `reports/data_quality.json`.
2. **Features.** Momentum, distance from normal price, arrivals, rain and temperature, news score, season,
   national trend, and last year's price move over the same weeks. Every feature at week *t* uses only
   data up to *t* (there is a test that rewrites the future and checks the features do not change).
3. **Forecast.** The target is the *h*-week log return, so one pooled model learns from every crop and mandi.
   Compared: naive, seasonal naive, ridge, gradient boosting.
4. **Uncertainty.** Quantile gradient boosting plus split-conformal calibration (conformalized quantile
   regression) gives an 80% range whose real coverage is checked in the backtest.
5. **Decide.** For each wait of 1 to 4 weeks: expected price x (1 - spoilage) - storage - interest, against the
   price today, plus the probability that waiting wins. It says WAIT only if the gain is at least 2% and
   that probability clears the farmer's risk setting (Cautious 75%, Balanced 65%, Risk-taking 55%).
6. **Explain.** Global permutation importance, and for each advice a "why" chart showing how much each
   family of signals (seasonality, arrivals, momentum...) moves the forecast versus typical conditions.

## What the simulated run shows (illustrative only)

| Check | Result on simulated data |
|---|---|
| Gradient boosting vs naive "no change" (MAE) | 8% better at 1 week, 20% better at 4 weeks (Diebold-Mariano p < 1e-5) |
| Ridge vs gradient boosting | within about 1%: the simulator is mostly linear, so complexity buys little |
| 80% range coverage, before / after conformal calibration | about 72-74% / 80% |
| Following the advice vs selling same day | +Rs 15 per quintal on average (+0.9%), waits in 17% of lots, loses money in 6% |
| "Always wait 2 weeks" | -Rs 105 per quintal on average (-4.7%) |
| Same forecasts, ignoring uncertainty | similar average, but the worst 5% of lots lose Rs 53 vs Rs 22 |
| Confidence labels on WAIT advice | High wins 73% of the time, Medium 59% |
| Tomato | advice is always SELL NOW: 4% weekly spoilage outweighs plausible price rises |

These show the machinery works and behaves sensibly. They say nothing about what you will find on real data,
where you should expect smaller gains, a bigger gap between models, and worse errors around policy shocks.

## Moving to real data

See `docs/DATA_SOURCES.md`. In short: download Agmarknet prices (and arrivals) for 3 crops and 5 or more
mandis, optionally weekly state rainfall and a headlines file, edit `MARKETS` and the name patterns in
`mandi/config.py`, then:

```bash
python run_pipeline.py --raw data/raw/prices_*.csv --arrivals data/raw/arrivals_*.csv \
    --weather data/raw/weather_weekly.csv --news data/raw/news_weekly.csv --test-start 2020-01-01
```

The summary, figures and app banner switch from SIMULATED to REAL automatically.

## Honest limitations

- Storage, spoilage and interest values in `config.py` are illustrative. Replace them with figures you can
  cite before presenting any "money saved" number.
- Each backtest week is treated as an independent lot. Real farmers sell once per harvest, and a large sale
  can move a small mandi's price.
- The probability of "waiting beats selling" treats the conformal range as a normal band on the log return.
  Conformal coverage is checked empirically, the normal shape is an approximation.
- Sudden policy shocks (export bans, stock limits) are only partly predictable from news. Report the error
  slice for shock weeks honestly; on simulated data it has only 59 cases.
- Versions used for development: Python 3.13, pandas 3.0, scikit-learn 1.9, numpy 2.5, scipy 1.18,
  matplotlib 3.11. Older versions are untested. The Streamlit file was syntax-checked and its logic
  (`mandi/service.py`) is covered by tests, but the UI itself could not be launched where this was built,
  so run it once and report any widget-level issue.

## Stretch goals worth doing

- Swap in LightGBM and compute SHAP values (`extras/shap_lightgbm_example.py`).
- Add a Temporal Fusion Transformer or N-HiTS as a fifth model and report whether it earns its complexity.
- Replace the lexicon in `mandi/news.py` with a fine-tuned multilingual transformer and report the ablation.
- Production thinking: a scheduled weekly refresh, an alert when rolling interval coverage drifts below target,
  and model versioning for `artifacts/advisor.joblib`.
