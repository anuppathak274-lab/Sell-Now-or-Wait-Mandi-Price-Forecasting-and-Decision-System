# 10-week plan (the code scaffold already covers the starred items)

| Week | Goal | Done when |
|---|---|---|
| 1 | Get real prices and arrivals for 3 crops and 5+ mandis; fix name patterns in `config.py` | `reports/data_quality.json` looks sane, banner says REAL |
| 2 | Exploratory analysis: seasonality, gaps, outliers, price spikes by crop | 4 clear plots and a list of data problems |
| 3 | Weather: get IMD data, aggregate to state-week | `--weather` file loads, rain features no longer empty |
| 4 | News: collect headlines, score them, read 100 by hand | `news_weekly.csv` plus a note on where the scorer is wrong |
| 5 | Features and baselines* | naive, seasonal naive and ridge reproduced and understood |
| 6 | Gradient boosting and the rolling backtest* | metrics table with significance tests |
| 7 | Conformal intervals and calibration* | coverage chart close to target at every horizon |
| 8 | Decision layer: source the cost numbers, risk settings, money simulation* | `policy_summary.csv` with cited assumptions |
| 9 | Explainability, error analysis, app polish* | "Where it fails" chapter drafted, app demoed to a friend |
| 10 | Report, slides, viva rehearsal | full dry run with the viva guide questions |

Stretch (only if weeks 1-9 are solid): LightGBM + SHAP, a transformer forecaster, a better news model.
