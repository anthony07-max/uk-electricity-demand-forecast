"""Streamlit app: GB electricity demand and a day-ahead forecasting model."""
from pathlib import Path
import json

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
st.set_page_config(page_title="GB electricity demand forecast", layout="wide")

NAMES = {"naive_2d": "Naive (2 days ago)", "seasonal_naive_7d": "Seasonal naive (last week)",
         "lgbm_calendar_lags": "LightGBM: calendar + lags", "lgbm_with_weather": "LightGBM: + weather"}


@st.cache_data
def load():
    daily = pd.read_csv(PROC / "daily.csv", parse_dates=["local_date"])
    cv = pd.read_csv(PROC / "cv_results.csv")
    hp = pd.read_csv(PROC / "holdout_predictions.csv", parse_dates=["ts_utc", "local_date"])
    hp["time"] = hp["ts_utc"].dt.tz_convert("Europe/London")
    peaks = pd.read_csv(PROC / "holdout_daily_peaks.csv", parse_dates=["local_date"])
    hf = pd.read_csv(PROC / "holdout_features.csv", parse_dates=["ts_utc", "local_date"])
    kf = json.loads((PROC / "key_findings.json").read_text())
    imp = pd.read_csv(PROC / "feature_importance.csv")
    return daily, cv, hp, peaks, hf, kf, imp


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "lgbm_demand_day_ahead.joblib")


daily, cv, hp, peaks, hf, kf, imp = load()
st.title("GB electricity demand: day-ahead forecasting")
st.caption("NESO national demand (half-hourly), Open-Meteo weather, GOV.UK bank holidays. Built by Anthony Adusei-Poku.")

c = st.columns(4)
h = kf["holdout"]
c[0].metric("2026 hold-out MAPE (LightGBM + weather)", f"{h['lgbm_with_weather']['mape_pct']:.2f}%")
c[1].metric("Same time last week", f"{h['seasonal_naive_7d']['mape_pct']:.2f}%")
c[2].metric("Daily peak MAPE: this model", f"{kf['holdout_daily_peak']['lgbm_with_weather']['mape_pct']:.2f}%")
c[3].metric("Daily peak MAPE: NESO day-ahead", f"{kf['holdout_daily_peak']['neso_day_ahead']['mape_pct']:.2f}%")

tab1, tab2, tab3, tab4 = st.tabs(["Demand history", "Model evaluation", "2026 forecasts", "What-if: temperature"])

with tab1:
    metric = st.radio("Daily measure", ["nd_mean", "nd_peak"], horizontal=True,
                      format_func=lambda x: {"nd_mean": "Daily mean", "nd_peak": "Daily peak"}[x])
    fig = px.line(daily, x="local_date", y=metric, labels={metric: "MW", "local_date": ""})
    st.plotly_chart(fig, width="stretch")
    d = daily[(daily["is_weekend"] == 0) & (daily["is_holiday"] == 0)]
    fig = px.scatter(d, x="temp", y="nd_mean", color="year", opacity=0.6,
                     labels={"temp": "Daily mean temperature (°C, 6-city average)", "nd_mean": "Daily mean demand (MW)"},
                     title="Weekday demand vs temperature")
    st.plotly_chart(fig, width="stretch")

with tab2:
    st.subheader("Expanding-window cross-validation (train on all earlier years, test on one year)")
    piv = cv.pivot(index="test_year", columns="model", values="mape_pct")[list(NAMES)].rename(columns=NAMES)
    st.dataframe(piv.style.format("{:.2f}%"), width="stretch")
    fig = px.bar(cv.replace({"model": NAMES}), x="test_year", y="mape_pct", color="model", barmode="group",
                 labels={"mape_pct": "MAPE (%)", "test_year": "Test year"})
    st.plotly_chart(fig, width="stretch")
    st.subheader("Feature importance (share of split gain)")
    st.plotly_chart(px.bar(imp.head(15)[::-1], x="share", y="feature", orientation="h"), width="stretch")

with tab3:
    dates = sorted(hp["local_date"].dt.date.unique())
    start = st.date_input("Week starting", value=dates[len(dates) // 2], min_value=dates[0], max_value=dates[-7])
    s = hp[(hp["local_date"].dt.date >= start) & (hp["local_date"].dt.date < start + pd.Timedelta(days=7))]
    fig = go.Figure()
    fig.add_scatter(x=s["time"], y=s["actual"], name="Actual", line=dict(color="black"))
    for m in ["lgbm_with_weather", "seasonal_naive_7d"]:
        fig.add_scatter(x=s["time"], y=s[m], name=NAMES[m])
    fig.update_layout(yaxis_title="MW")
    st.plotly_chart(fig, width="stretch")
    st.subheader("Daily peak: this model vs NESO's published day-ahead forecast")
    fig = go.Figure()
    fig.add_scatter(x=peaks["local_date"], y=peaks["actual_peak"], name="Actual peak", line=dict(color="black"))
    fig.add_scatter(x=peaks["local_date"], y=peaks["neso_peak_forecast"], name="NESO day-ahead")
    fig.add_scatter(x=peaks["local_date"], y=peaks["model_peak"], name="This model")
    st.plotly_chart(fig, width="stretch")

with tab4:
    st.write("Pick a 2026 day and shift the temperature to see how the model's forecast responds. "
             "The model was trained on 2019-2025 only.")
    bundle = load_model()
    day = st.selectbox("Day", sorted(hf["local_date"].dt.date.unique())[::-1])
    shift = st.slider("Temperature change (°C)", -8.0, 8.0, 0.0, 0.5)
    x = hf[hf["local_date"].dt.date == day].copy()
    base = bundle["model"].predict(x[bundle["features"]])
    x["temp_c"] += shift
    x["temp_24h_mean"] += shift
    x["heating_degrees"] = (15.5 - x["temp_c"]).clip(lower=0)
    x["cooling_degrees"] = (x["temp_c"] - 22).clip(lower=0)
    new = bundle["model"].predict(x[bundle["features"]])
    t = x["ts_utc"].dt.tz_convert("Europe/London")
    fig = go.Figure()
    fig.add_scatter(x=t, y=x["nd"], name="Actual", line=dict(color="black"))
    fig.add_scatter(x=t, y=base, name="Forecast (actual weather)")
    fig.add_scatter(x=t, y=new, name=f"Forecast ({shift:+.1f}°C)")
    fig.update_layout(yaxis_title="MW")
    st.plotly_chart(fig, width="stretch")
    st.metric("Change in daily energy (MWh)", f"{(new - base).sum() / 2:,.0f}")
