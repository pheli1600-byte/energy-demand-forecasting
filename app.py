"""Streamlit app: compare day-ahead demand forecasts on any week of 2014.

Run with:  streamlit run app.py
"""

import datetime as dt

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from forecast import backtest, build_features, load_hourly
from forecast.evaluate import error_by_temperature

st.set_page_config(page_title="Energy Demand Forecasting", layout="wide")


@st.cache_data
def setup():
    raw = load_hourly()
    scores, preds = backtest(build_features(raw))
    return raw, scores, preds


raw, scores, preds = setup()
models = [c for c in preds.columns if c != "actual"]

st.title("Day-Ahead Electricity Demand Forecasting")
st.caption(
    "Victoria, Australia. Hourly demand (AEMO) and Melbourne temperature (Bureau of Meteorology), 2012-2014. "
    "Models train on 2012-2013 and are scored on all of 2014, which they never saw."
)

st.subheader("Backtest scores, 2014")
st.dataframe(scores.round(2), hide_index=True, width="stretch")

st.subheader("Forecast vs. actual")
start = st.date_input("Week starting", value=dt.date(2014, 1, 13),
                      min_value=dt.date(2014, 1, 1), max_value=dt.date(2014, 12, 24))
chosen = st.multiselect("Models", models, default=models[1:])
week = preds.loc[str(start): str(start + dt.timedelta(days=6))]

fig = go.Figure()
fig.add_trace(go.Scatter(x=week.index, y=week["actual"], name="Actual", line=dict(color="black", width=2)))
for m in chosen:
    fig.add_trace(go.Scatter(x=week.index, y=week[m], name=m, line=dict(width=1.5)))
fig.update_layout(yaxis_title="Demand (hourly average)", height=420, legend=dict(orientation="h", y=-0.2))
st.plotly_chart(fig, width="stretch")
temps = raw["temperature_c"].reindex(week.index)
st.caption(f"Temperature this week: {temps.min():.0f}°C to {temps.max():.0f}°C.  "
           "Tip: the week of 13 January 2014 includes a four-day heatwave above 40°C.")

left, right = st.columns(2)
with left:
    st.subheader("Demand is U-shaped in temperature")
    sample = raw.sample(4000, random_state=0)
    st.plotly_chart(
        px.scatter(sample, x="temperature_c", y="demand", opacity=0.3,
                   labels={"temperature_c": "Temperature (°C)", "demand": "Demand"}),
        width="stretch",
    )
with right:
    st.subheader("Error by temperature")
    pick = st.selectbox("Model", models, index=len(models) - 1)
    st.dataframe(error_by_temperature(preds, raw["temperature_c"], pick).round(2), width="stretch")
    st.caption("Errors grow on hot days. 17 hours in 2014 were hotter than anything in the training data.")
