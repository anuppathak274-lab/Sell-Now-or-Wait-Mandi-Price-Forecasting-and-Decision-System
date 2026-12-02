# Viva guide

## 10-second pitch
"It predicts mandi prices one to four weeks ahead and tells a farmer whether to sell today or wait, with
a confidence level, after counting spoilage and storage costs."

## 2-minute pitch
1. **Problem.** A farmer holding onions has to guess whether prices will rise enough to cover storage and
   spoilage. Today that is a gut call.
2. **Data.** Daily Agmarknet prices and arrivals, rainfall, and news headlines, cleaned into a weekly panel
   for 3 crops and 5 mandis. The cleaning is real work: spellings, duplicates, typos, gaps.
3. **Forecast.** I predict the *percentage price change* over 1 to 4 weeks and compare four models fairly with a
   walk-forward backtest (the model only ever sees the past).
4. **Uncertainty.** The forecast is a range, calibrated so that about 80% of real outcomes fall inside it. I
   measured that, I did not assume it.
5. **Decision.** The range plus costs becomes "sell now" or "wait N weeks" with a probability, tuned to how
   careful the farmer wants to be.
6. **Result.** State the real-data numbers here: accuracy vs naive, coverage, and rupees per quintal gained vs
   lost compared with selling the same day and with always waiting.

## Questions you should expect

**Why not a random train/test split?** Prices are autocorrelated, so a random split puts next week's price
in training while testing on this week. That leaks the future and inflates accuracy. I retrain on a rolling
basis and only use rows whose outcome was already known at the retraining date. A test in the repo
(`test_backtest_splits_respect_the_retraining_date`) enforces it.

**How do you know your features do not leak?** `test_features_never_look_ahead` rewrites every value after a
cutoff date and checks that no feature at or before the cutoff changes.

**Why predict returns instead of prices?** A 5% rise means the same thing for tomato and potato, so one model
learns from all 15 series, and the target is roughly stationary.

**What does "80% range" mean and how do you know it is right?** About 4 in 5 actual prices land inside it.
Plain quantile models are usually too narrow (they were on the simulated data, about 72-74% coverage);
the conformal step widens them using recent errors. Quote your own real-data coverage before and after.

**Is the money-saved figure real?** It is a replay: for every past week I ask what the advice would have
said, then use the *actual* later price and the same storage, spoilage and interest costs for every
strategy. It depends on cost assumptions I list and source, and it treats each week as an independent lot.
Say that before they ask.

**Your gradient boosting barely beats ridge. Why use it?** Say what your results show. If they are close,
the honest answer is that the signal is mostly linear and the complex model adds little, and that the
useful parts of the project are the calibrated uncertainty and the decision layer. Do not hide a null result.

**What happens during policy shocks?** Open the "Where the model is weaker" table. Report the error and
coverage in news-shock weeks and the number of cases. The model cannot foresee an unannounced export ban;
it can only react to news after it appears.

**Why does tomato always say sell now?** It loses about 4% of its value per week in storage (an assumption you
state and source), which outweighs the price rises the model can predict. That is a finding, not a bug.

**Who would use this and how would it run in production?** Weekly data refresh, retrain on a schedule,
monitor rolling interval coverage and alert if it drifts, version the model artifact. Delivery through an SMS
or WhatsApp message in a local language is more realistic for farmers than a web app.

**What would you do next?** Better news NLP, more mandis, a transformer forecaster compared properly,
sourced storage costs from a field survey, and a trial with real farmers.

## Three-minute demo script
1. Show the raw messy file, then `reports/data_quality.json`: "19 spellings became 5 mandis."
2. Open the app: pick Onion, a mandi, 100 quintals, Cautious then Risk-taking. Show the advice changing.
3. Show the "Why this advice?" chart, then the conformal coverage chart.
4. Show the money chart: advice vs always wait vs selling the same day. Point at the loss from always waiting.
5. Close on the limitations slide. Admitting limits first earns more trust than being caught on them.
