# Run summary (auto-generated)

> **DATA SOURCE: SIMULATED (no real data supplied; numbers are NOT findings about Indian mandis)**

Backtest start 2023-01-01, models refit every 13 weeks, 4 horizons, 2,268 simulated lots.

## Data quality
- 23,489 raw rows; 15 commodity spellings and 19 market spellings merged into 3 crops and 5 mandis.
- Removed 233 duplicates, 91 typo prices (3x off the week's median) and 440 rows with no usable price/date.
- 295 short gaps (<= 3 weeks) interpolated; 19 longer gaps left missing.

## Forecast accuracy (rolling-origin backtest)
| h | model | MAE_rs_per_qtl | MAPE_pct | direction_accuracy | skill_vs_naive |
|---|---|---|---|---|---|
| 1 | naive | 93.511 | 4.655 | - | 0.000 |
| 1 | seasonal_naive | 127.703 | 6.281 | 0.536 | -0.366 |
| 1 | ridge | 84.403 | 4.241 | 0.645 | 0.097 |
| 1 | gbm_q50 | 86.325 | 4.329 | 0.635 | 0.077 |
| 2 | naive | 144.438 | 7.147 | - | 0.000 |
| 2 | seasonal_naive | 190.355 | 9.319 | 0.550 | -0.318 |
| 2 | ridge | 123.325 | 6.181 | 0.676 | 0.146 |
| 2 | gbm_q50 | 126.719 | 6.302 | 0.676 | 0.123 |
| 3 | naive | 185.826 | 9.167 | - | 0.000 |
| 3 | seasonal_naive | 238.335 | 11.616 | 0.598 | -0.283 |
| 3 | ridge | 156.171 | 7.820 | 0.692 | 0.160 |
| 3 | gbm_q50 | 157.059 | 7.785 | 0.703 | 0.155 |
| 4 | naive | 220.566 | 10.859 | - | 0.000 |
| 4 | seasonal_naive | 270.299 | 13.168 | 0.624 | -0.225 |
| 4 | ridge | 179.435 | 8.969 | 0.719 | 0.186 |
| 4 | gbm_q50 | 177.190 | 8.763 | 0.708 | 0.197 |

- Gradient boosting beats the naive 'no change' forecast by 8% (h=1), 12% (h=2), 15% (h=3), 20% (h=4) in MAE.
- Diebold-Mariano p-values vs naive: h=1: 2.14e-06, h=2: 2.01e-07, h=3: 6.33e-07, h=4: 8.83e-08.
- Ridge (linear) MAE is within 1% of gradient boosting on average. If that gap is small on your data too, say so: it means the extra model complexity buys little there.

## Prediction intervals
| h | interval | coverage | mean_width_pct_of_price |
|---|---|---|---|
| 1 | raw quantile band | 0.736 | 12.144 |
| 1 | conformal band | 0.809 | 14.269 |
| 2 | raw quantile band | 0.727 | 17.455 |
| 2 | conformal band | 0.799 | 20.535 |
| 3 | raw quantile band | 0.718 | 21.393 |
| 3 | conformal band | 0.800 | 25.770 |
| 4 | raw quantile band | 0.739 | 24.881 |
| 4 | conformal band | 0.800 | 29.377 |

## Sell-or-wait advice replayed on the backtest weeks
Gains are Rs per quintal versus selling that same week, using actual later prices and the storage / spoilage / interest assumptions in `mandi/config.py`.

| label | share_of_lots_waited | mean_gain_rs_per_qtl | mean_gain_pct_of_price | pct_lots_better_than_sell_now | pct_lots_worse_than_sell_now | worst_5pct_gain_rs_per_qtl |
|---|---|---|---|---|---|---|
| Follow the advice (with uncertainty) | 0.17 | 13.50 | 0.79 | 11.07 | 6.08 | -26.73 |
| Same forecast, ignore uncertainty | 0.22 | 16.01 | 0.97 | 13.67 | 8.20 | -53.58 |
| Always wait 2 weeks | 1.00 | -105.40 | -4.66 | 29.85 | 70.15 | -451.44 |
| Perfect hindsight (upper bound) | 0.47 | 67.67 | 3.74 | 46.91 | 0.00 | 0.00 |

Confidence labels, WAIT advices only:
| confidence | n_wait_advices | mean_gain_rs_per_qtl | win_rate |
|---|---|---|---|
| High | 191.000 | 117.841 | 0.728 |
| Medium | 198.000 | 40.927 | 0.566 |

Sensitivity to the farmer's risk setting:
| risk_profile | required_confidence | share_of_lots_waited | mean_gain_rs_per_qtl | pct_lots_worse_than_sell_now | worst_5pct_gain_rs_per_qtl |
|---|---|---|---|---|---|
| Cautious | 0.750 | 0.090 | 9.988 | 2.690 | 0.000 |
| Balanced | 0.650 | 0.172 | 13.497 | 6.085 | -26.733 |
| Risk-taking | 0.550 | 0.219 | 16.013 | 8.201 | -53.582 |

## Where the model is weaker
| slice | value | n | MAE_gbm_log_return | MAE_naive_log_return | interval_coverage |
|---|---|---|---|---|---|
| crop | Onion | 765 | 0.0642 | 0.0714 | 0.8065 |
| crop | Potato | 762 | 0.0609 | 0.0673 | 0.8163 |
| crop | Tomato | 775 | 0.0632 | 0.0751 | 0.7755 |
| regime | calm week | 2243 | 0.0631 | 0.0719 | 0.7976 |
| regime | news shock week | 59 | 0.0507 | 0.0472 | 0.8644 |

## What the model relies on (permutation importance, 2-week horizon)
| group | importance |
|---|---|
| Price vs. its normal level | 0.00859 |
| Arrivals (supply) | 0.00597 |
| Rain and weather | 0.00178 |
| Recent price momentum | 0.00098 |
| Seasonal pattern | 0.00057 |
| Crop / market identity | 0.00009 |
| Price volatility | -0.00010 |
| News and policy signals | -0.00061 |
Values near zero or below mean scrambling that group did not hurt accuracy, i.e. the model found no reliable signal there. Correlated features share credit, so read groups, not single columns.

## Example advice
SELL NOW, confidence Medium. Waiting is not expected to pay. After spoilage, storage and interest, even the best option (wait 1 week(s)) is expected to leave you Rs 83/qtl worse off than selling today.

## Read this before quoting any number
- If the data source above says SIMULATED, none of these figures describe real mandis. Re-run with `--raw` on real Agmarknet data before putting numbers in a report.
- Storage, spoilage and interest values are illustrative defaults, not sourced estimates.
- Each backtest week is treated as an independent lot; real farmers sell once per harvest, and large sales move mandi prices.