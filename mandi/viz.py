"""Charts (matplotlib, headless-safe). Palette: validated categorical slots 1-4
(blue, orange, aqua, yellow) in fixed order, blue/red diverging pair for signed
bars, text always in ink tokens, thin marks, recessive hairline grid."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e34948"
SERIES = [BLUE, ORANGE, AQUA, YELLOW]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "legend.fontsize": 9,
})


def _style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _rs(ax, axis="y"):
    fmt = FuncFormatter(lambda v, _: f"Rs {v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def save_fig(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def fan_chart(history: pd.DataFrame, advice, last_week: pd.Timestamp, title: str):
    """Last year of prices plus the 1-4 week forecast with its likely range."""
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    _style(ax)
    h = history.tail(52)
    ax.plot(h["week"], h["modal"], color=BLUE, lw=2, solid_capstyle="round", label="Past prices")

    opts = advice.options
    xs = [last_week] + [last_week + pd.Timedelta(weeks=o.wait_weeks) for o in opts]
    med = [advice.price_now] + [o.expected_price for o in opts]
    lo = [advice.price_now] + [o.price_low for o in opts]
    hi = [advice.price_now] + [o.price_high for o in opts]
    ax.fill_between(xs, lo, hi, color=ORANGE, alpha=0.14, linewidth=0, label="Likely range (80%)")
    ax.plot(xs, med, color=ORANGE, lw=2, solid_capstyle="round", label="Forecast (median)")
    ax.hlines(advice.price_now, last_week, xs[-1], color=MUTED, lw=0.9)
    ax.text(xs[-1] + pd.Timedelta(days=5), advice.price_now, f"price today\nRs {advice.price_now:,.0f}",
            va="center", ha="left", color=INK2, fontsize=8.5)

    if advice.action == "WAIT":
        o = next(o for o in opts if o.wait_weeks == advice.wait_weeks)
        x = last_week + pd.Timedelta(weeks=o.wait_weeks)
        ax.plot([x], [o.expected_price], "o", ms=9, color=ORANGE, mec=SURFACE, mew=2, zorder=5)
        ax.annotate(f"best: sell in {o.wait_weeks} wk", (x, o.expected_price), xytext=(-8, 14),
                    textcoords="offset points", ha="right", color=INK2, fontsize=9)
    else:
        ax.plot([last_week], [advice.price_now], "o", ms=9, color=BLUE, mec=SURFACE, mew=2, zorder=5)
        ax.annotate("best: sell now", (last_week, advice.price_now), xytext=(-8, 14),
                    textcoords="offset points", ha="right", color=INK2, fontsize=9)

    _rs(ax)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(mdates.AutoDateLocator()))
    ax.set_xlim(h["week"].min(), xs[-1] + pd.Timedelta(weeks=11))
    ax.set_title(title)
    ax.set_ylabel("Price per quintal")
    ax.legend(loc="upper left", ncol=3)
    return fig


def mae_bars(point_metrics: pd.DataFrame):
    models = [("naive", "Naive (no change)"), ("seasonal_naive", "Seasonal naive"),
              ("ridge", "Ridge (linear)"), ("gbm_q50", "Gradient boosting")]
    hs = sorted(point_metrics["h"].unique())
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    _style(ax)
    w = 0.18
    for i, (m, label) in enumerate(models):
        vals = [point_metrics[(point_metrics["h"] == h) & (point_metrics["model"] == m)]
                ["MAE_rs_per_qtl"].iloc[0] for h in hs]
        ax.bar(np.arange(len(hs)) + (i - 1.5) * (w + 0.02), vals, w, color=SERIES[i], label=label)
    ax.set_xticks(range(len(hs)), [f"{h} wk ahead" for h in hs])
    _rs(ax)
    ax.set_ylabel("Average error per quintal")
    ax.set_title("Forecast error by horizon (lower is better)")
    ax.legend(loc="upper left", ncol=2)
    return fig


def coverage_chart(interval_metrics: pd.DataFrame, nominal: float = 0.8):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    _style(ax)
    for i, (key, label) in enumerate([("raw quantile band", "Before calibration"),
                                      ("conformal band", "After conformal calibration")]):
        d = interval_metrics[interval_metrics["interval"] == key].sort_values("h")
        ax.plot(d["h"], d["coverage"], color=[ORANGE, BLUE][i], lw=2, marker="o", ms=8,
                mec=SURFACE, mew=2, label=label)
    ax.axhline(nominal, color=MUTED, lw=0.9)
    ax.text(ax.get_xlim()[1], nominal, " target 80%", va="center", ha="left", color=INK2, fontsize=8.5)
    ax.set_xticks(sorted(interval_metrics["h"].unique()), [f"{h} wk" for h in sorted(interval_metrics["h"].unique())])
    ax.set_ylim(0.6, 0.95)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel("Actual prices inside the range")
    ax.set_title("Do the price ranges deserve their confidence?")
    ax.legend(loc="lower right")
    return fig


def money_chart(by_crop: pd.DataFrame):
    keys = [("model", "Follow the advice"), ("point_rule", "Same forecast, ignore uncertainty"),
            ("always_wait_2w", "Always wait 2 weeks"), ("oracle", "Perfect hindsight (upper bound)")]
    crops = sorted(by_crop["crop"].unique())
    fig, ax = plt.subplots(figsize=(7.8, 3.9))
    _style(ax)
    w = 0.17
    for i, (k, label) in enumerate(keys):
        vals = [by_crop[(by_crop["crop"] == c) & (by_crop["strategy"] == k)]["mean_gain_rs_per_qtl"].iloc[0]
                for c in crops]
        ax.bar(np.arange(len(crops)) + (i - 1.5) * (w + 0.02), vals, w, color=SERIES[i], label=label)
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xticks(range(len(crops)), crops)
    _rs(ax)
    ax.set_ylabel("Average gain vs. selling the same day\n(per quintal, after storage costs)")
    ax.set_title("Money gained or lost by strategy (backtest, simulated costs)")
    ax.legend(loc="lower left", fontsize=8)
    return fig


def importance_chart(group_imp: pd.DataFrame, title="What the model relies on"):
    d = group_imp.sort_values("importance")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    _style(ax, grid="x")
    ax.barh(d["group"], d["importance"], height=0.5, color=BLUE)
    for y, v in enumerate(d["importance"]):
        ax.text(v, y, f"  {v:.4f}", va="center", ha="left", color=INK2, fontsize=8.5)
    ax.set_xlim(0, d["importance"].max() * 1.18)
    ax.set_xlabel("Increase in forecast error when the signals are scrambled")
    ax.set_title(title)
    return fig


def contribution_chart(contribs: dict, h: int):
    d = pd.Series(contribs).sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.3))
    _style(ax, grid="x")
    ax.barh(d.index, d.values, height=0.5, color=[BLUE if v >= 0 else RED for v in d.values])
    ax.axvline(0, color=AXIS, lw=1)
    span = max(abs(d.values).max(), 0.01)
    for y, v in enumerate(d.values):
        ax.text(v + (0.02 * span if v >= 0 else -0.02 * span), y, f"{v:+.1%}", va="center",
                ha="left" if v >= 0 else "right", color=INK2, fontsize=8.5)
    ax.set_xlim(-span * 1.35, span * 1.35)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0%}"))
    ax.set_xlabel(f"Effect on the {h}-week price forecast vs. typical conditions  (blue up, red down)")
    ax.set_title("Why this advice?")
    return fig
