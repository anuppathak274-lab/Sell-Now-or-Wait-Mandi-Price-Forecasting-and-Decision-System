# data/raw

Put real downloads here. The files starting with `SYNTHETIC_` are produced by the simulator in
`mandi/synthetic.py` so the project can run offline. They are NOT real data. Delete them before you submit.

Expected formats (column names are matched loosely, case and punctuation ignored):

| File | Columns |
|---|---|
| prices | a date column (dd/mm/yyyy or yyyy-mm-dd), market, commodity, min / max / modal price (Rs per quintal); arrivals optional |
| arrivals (if separate) | date, market, commodity, an arrival quantity in tonnes |
| weather | week or date, state, rain_mm, temp_c |
| news | week or date, crop, news_score (-1 to +1) |

See `docs/DATA_SOURCES.md`.
