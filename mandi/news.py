"""A transparent, dictionary-based headline scorer (the NLP baseline).

Score runs from -1 (price-lowering news) to +1 (price-raising news) for the
named crop. It is deliberately simple so you can explain every number. For a
stronger version, replace `headline_score` with a fine-tuned multilingual
transformer and keep the rest of the pipeline unchanged; the report should then
compare the two (lexicon vs. transformer) as an ablation.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import COMMODITY_PATTERNS
from .data_loader import parse_dates, to_week_end

PRICE_LOWERING = [
    r"export ban", r"export curb", r"stock limit", r"import(s|ed)?\b", r"duty cut",
    r"bumper", r"glut", r"surplus", r"record arrivals?", r"prices? (fall|crash|plunge|slump|tumble)",
    r"farmers? dump", r"oversupply",
]
PRICE_RAISING = [
    r"shortage", r"flood", r"heavy rain", r"unseasonal rain", r"crop damage", r"crop loss",
    r"pest attack", r"supply (crunch|disruption)", r"prices? (surge|soar|spike|jump|rise)",
    r"export duty (removed|withdrawn|cut)", r"msp hike", r"demand surge", r"heatwave",
]


def headline_score(text: str) -> float:
    t = str(text).lower()
    up = sum(bool(re.search(p, t)) for p in PRICE_RAISING)
    down = sum(bool(re.search(p, t)) for p in PRICE_LOWERING)
    return 0.0 if up + down == 0 else (up - down) / (up + down)


def weekly_news_scores(headlines: pd.DataFrame) -> pd.DataFrame:
    """headlines: columns `date`, `headline`. Returns week x crop mean score."""
    df = headlines.copy()
    df["date"] = parse_dates(df["date"])
    df = df.dropna(subset=["date"])
    df["week"] = to_week_end(df["date"])
    df["score"] = df["headline"].map(headline_score)
    rows = []
    for crop, pat in COMMODITY_PATTERNS.items():
        hit = df[df["headline"].str.lower().str.contains(pat, regex=True)]
        if len(hit):
            g = hit.groupby("week", as_index=False)["score"].mean()
            g["crop"] = crop
            rows.append(g.rename(columns={"score": "news_score"}))
    if not rows:
        return pd.DataFrame(columns=["week", "crop", "news_score"])
    out = pd.concat(rows, ignore_index=True)
    out["news_score"] = out["news_score"].clip(-1, 1).astype(float)
    return out[["week", "crop", "news_score"]]
