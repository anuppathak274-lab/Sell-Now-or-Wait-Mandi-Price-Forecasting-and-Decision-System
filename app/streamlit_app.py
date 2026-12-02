"""Streamlit front-end. Run:  streamlit run app/streamlit_app.py
(after `python run_pipeline.py` has created artifacts/advisor.joblib)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from mandi import viz
from mandi.config import DEFAULT_RISK, FIGURES, REPORTS, RISK_PROFILES, STORAGE
from mandi.decision import HoldingCosts
from mandi.service import ADVISOR_PATH, Advisor

st.set_page_config(page_title="Sell now or wait?", layout="wide")


@st.cache_resource
def load_advisor() -> Advisor:
    return Advisor.load()


if not ADVISOR_PATH.exists():
    st.error("No trained model found. Run `python run_pipeline.py` in the project folder first.")
    st.stop()
advisor = load_advisor()

st.title("Sell now or wait?")
st.caption("Mandi price forecasts for the next 1 to 4 weeks, turned into a sell-or-wait recommendation "
           "that accounts for spoilage, storage and interest.")
if str(advisor.meta["data_source"]).startswith("SIMULATED"):
    st.warning("This model was trained on SIMULATED data. Prices and advice below are a demonstration, "
               "not real market guidance.")

tab_advice, tab_quality, tab_about = st.tabs(["Advice", "How good is it?", "About"])

with tab_advice:
    with st.sidebar:
        st.header("Your lot")
        crop = st.selectbox("Crop", advisor.crops)
        market = st.selectbox("Mandi", advisor.markets_for(crop))
        qty = st.number_input("Quantity (quintals)", min_value=1.0, value=100.0, step=10.0)
        risk = st.select_slider("How careful are you?", options=list(RISK_PROFILES),
                                value=DEFAULT_RISK,
                                help="Cautious waits only when the model is very sure.")
        with st.expander("Storage assumptions"):
            base = STORAGE[crop]
            spoil = st.number_input("Spoilage (% of value lost per week)", 0.0, 20.0,
                                    float(base["spoilage_pct_per_week"]), 0.1, key=f"sp_{crop}")
            store = st.number_input("Storage cost (Rs per quintal per week)", 0.0, 200.0,
                                    float(base["storage_rs_per_qtl_per_week"]), 1.0, key=f"st_{crop}")
            interest = st.number_input("Interest on money tied up (% per year)", 0.0, 60.0, 12.0, 0.5)
        costs = HoldingCosts(spoil, store, interest / 100.0)

    res = advisor.advise(crop, market, qty, risk, costs)
    adv = res["advice"]

    headline = "SELL NOW" if adv.action == "SELL NOW" else f"WAIT {adv.wait_weeks} WEEK(S)"
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Recommendation", headline)
    c2.metric("Confidence", adv.confidence, f"{adv.confidence_prob:.0%}", delta_color="off")
    c3.metric("Price today", f"Rs {adv.price_now:,.0f}/qtl")
    c4.metric("Expected extra earnings", f"Rs {adv.expected_gain_total:,.0f}",
              help="Total for your quantity, after storage costs, spoilage and interest.")
    st.write(adv.reason)
    st.caption(f"Based on prices up to the week ending {res['as_of']:%d %b %Y}.")

    fig = viz.fan_chart(res["history"], adv, res["as_of"], f"{crop}, {market}")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Why this advice?")
    for line in res["explanation"]:
        st.markdown(f"- {line}")
    fig2 = viz.contribution_chart(res["contributions"], res["explained_horizon"])
    st.pyplot(fig2)
    plt.close(fig2)

    st.subheader("All waiting options")
    t = res["forecast_table"].copy()
    for col in ["Expected price", "Likely low", "Likely high", "Break-even price", "Net gain / qtl"]:
        t[col] = t[col].map(lambda v: f"Rs {v:,.0f}")
    t["Chance of beating today"] = t["Chance of beating today"].map(lambda v: f"{v:.0%}")
    st.dataframe(t, hide_index=True, use_container_width=True)

with tab_quality:
    st.write("Honest scorecard from the rolling-origin backtest (models only ever see the past).")
    pm = REPORTS / "metrics_point.csv"
    if pm.exists():
        d = pd.read_csv(pm)
        d = d[d["model"].isin(["naive", "ridge", "gbm_q50"])]
        st.dataframe(d[["h", "model", "MAE_rs_per_qtl", "MAPE_pct", "direction_accuracy", "skill_vs_naive"]]
                     .round(3), hide_index=True, use_container_width=True)
    cols = st.columns(2)
    for col, name in zip(cols, ["mae_by_horizon.png", "interval_coverage.png"]):
        if (FIGURES / name).exists():
            col.image(str(FIGURES / name))
    for name in ["money_by_strategy.png", "feature_group_importance.png"]:
        if (FIGURES / name).exists():
            st.image(str(FIGURES / name))
    if (REPORTS / "summary.md").exists():
        with st.expander("Full auto-generated report"):
            st.markdown((REPORTS / "summary.md").read_text())

with tab_about:
    st.markdown(
        """
**What it does.** Predicts the price change over the next 1 to 4 weeks for a crop in a mandi, gives a
range that is calibrated so roughly 4 in 5 real outcomes fall inside it, then compares waiting with
selling today after spoilage, storage and interest.

**What it does not do.** It cannot foresee sudden policy changes or one-off events, it ignores that
a large sale can move a local price, and its storage and spoilage numbers are assumptions you can change in the sidebar.
It supports a decision; it does not replace the farmer's judgement.
        """
    )
