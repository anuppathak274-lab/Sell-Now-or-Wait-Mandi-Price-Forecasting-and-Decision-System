# Getting real data

You need three inputs. Only the first is essential.

## 1. Mandi prices and arrivals (essential)

**Option A: CEDA, Ashoka University** (https://agmarknet.ceda.ashoka.edu.in)
A cleaned copy of the Ministry of Agriculture's Agmarknet data. As I read its documentation page, prices
start in 2001 and arrivals in 2000, there are 4,000+ markets and 344 commodities, and CSV downloads are
offered. Prices come with date, state, district, market, commodity, variety, grade and min / max / modal
price in Rs per quintal; **arrivals (tonnes) are a separate file**. The same page says the data runs through
early 2022 and is updated monthly, so check how recent the download actually is. It states no licence or
citation format: cite the source and contact the maintainers before you publish anything built on it.

Run it with the separate arrivals file:

```bash
python run_pipeline.py --raw data/raw/prices_*.csv --arrivals data/raw/arrivals_*.csv --test-start 2020-01-01
```

A sensible split for a 2022-ending dataset: learn from 2012-2019 and backtest 2020-2022. That window contains
the Covid disruption and the onion export restrictions of 2019-20, which makes the error analysis chapter
interesting (check the dates against news before you cite them).

**Option B: data.gov.in "Current Daily Price of Various Commodities from Various Markets (Mandi)"**
(https://data.gov.in/resource/current-daily-price-various-commodities-various-markets-mandi)
This is a daily feed of current prices, not a history. To use it you would pull it every day with a
scheduler and build your own archive, which only helps if your project runs for months. Fine for
refreshing a live demo; not for the backtest.

**Check before you train**

- Pick 3 crops (tomato, onion, potato) and 5 or more mandis with few missing weeks. Look at
  `reports/data_quality.json` after the first run: if a mandi has long gaps, swap it out.
- Add each mandi to `MARKETS` and each spelling variant you meet to `MARKET_PATTERNS` and
  `COMMODITY_PATTERNS` in `mandi/config.py`. Rows with names that match no pattern are dropped and counted.
- Prices are Rs per quintal. If a file uses Rs per kg, multiply by 100.

## 2. Weather (recommended)

IMD publishes gridded rainfall and temperature. The PyPI package `imdlib`
(https://pypi.org/project/imdlib/) is described as a tool for handling and downloading IMD gridded data.
Average the grid cells inside each state (you need a state boundary file) to weekly values and save:

```
week,state,rain_mm,temp_c
2019-01-06,Maharashtra,0.4,24.1
```

Daily rows are fine: the loader sums rain and averages temperature per week. State names must match the
`MARKETS` values. Pass it with `--weather`. If you skip it, the weather features are simply empty.

## 3. News (optional, but it is your NLP component)

Collect headlines about onion, tomato and potato prices, export curbs, MSP and weather damage. Respect each
site's terms and robots.txt, or use an archive you are allowed to use. Save `date,headline` and convert:

```python
import pandas as pd
from mandi.news import weekly_news_scores
heads = pd.read_csv("data/raw/headlines.csv")          # columns: date, headline
weekly_news_scores(heads).to_csv("data/raw/news_weekly.csv", index=False)
```

Then pass `--news data/raw/news_weekly.csv`. The scorer in `mandi/news.py` is a transparent word list
(-1 price-lowering ... +1 price-raising). Read 100 headlines against its scores and write down where it is
wrong; that is a stronger report section than any claim of accuracy. To upgrade, fine-tune a multilingual
transformer and compare the two as an ablation.

## After the first real run

1. Open `reports/summary.md`; the banner must say REAL.
2. Replace the storage and spoilage numbers in `mandi/config.py` with sourced ones and note the sources.
3. Re-check the "Where the model is weaker" table and write about it honestly.
4. Delete `data/raw/SYNTHETIC_*` so nobody mistakes them for data.
