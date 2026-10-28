"""Tests for the data cleaning and feature pipeline (no downloads needed)."""
import numpy as np
import pandas as pd
import pytest

from clean import parse_settlement_date, settlement_to_utc
from features import add_calendar, add_lags, add_weather, build_features, FEATURES_ALL
from train import mae, mape


def make_hh(days=30, start="2024-03-01"):
    idx = pd.date_range(start, periods=days * 48, freq="30min", tz="UTC")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"nd": 25000 + rng.normal(0, 500, len(idx)),
                       "temp_c": 8 + rng.normal(0, 2, len(idx)),
                       "radiation_wm2": rng.uniform(0, 600, len(idx)),
                       "wind_kmh": 15.0, "cloud_pct": 50.0,
                       "embedded_solar_capacity": 20000.0, "embedded_wind_capacity": 6500.0}, index=idx)
    return df


def test_parse_three_date_styles():
    s = pd.Series(["01-JAN-2019", "31-Dec-23", "2025-10-07"])
    out = parse_settlement_date(s)
    assert list(out.dt.strftime("%Y-%m-%d")) == ["2019-01-01", "2023-12-31", "2025-10-07"]


def test_iso_dates_not_read_day_first():
    # 2026-10-07 must be 7 October, not 10 July
    assert parse_settlement_date(pd.Series(["2026-10-07"])).iloc[0].month == 10


def test_settlement_period_to_utc_handles_bst_and_clock_change():
    # summer: period 1 starts at local midnight = 23:00 UTC the previous day
    t = settlement_to_utc(pd.Series(pd.to_datetime(["2025-07-01"])), pd.Series([1]))
    assert t.iloc[0] == pd.Timestamp("2025-06-30 23:00", tz="UTC")
    # autumn clock change day has 50 periods; period 50 starts at 23:30 local GMT
    t = settlement_to_utc(pd.Series(pd.to_datetime(["2025-10-26"])), pd.Series([50]))
    assert t.iloc[0] == pd.Timestamp("2025-10-26 23:30", tz="UTC")
    # spring clock change day has 46 periods; period 46 starts at 23:30 local BST = 22:30 UTC
    t = settlement_to_utc(pd.Series(pd.to_datetime(["2025-03-30"])), pd.Series([46]))
    assert t.iloc[0] == pd.Timestamp("2025-03-30 22:30", tz="UTC")


def test_calendar_flags_holidays_and_weekends():
    df = make_hh(days=10, start="2025-12-20")
    out = add_calendar(df, pd.Series(pd.to_datetime(["2025-12-25", "2025-12-26"])))
    xmas = out[out["local_date"] == "2025-12-25"]
    assert (xmas["is_holiday"] == 1).all() and (xmas["is_xmas_period"] == 1).all()
    assert (out[out["local_date"] == "2025-12-21"]["is_weekend"] == 1).all()  # Sunday
    assert (out[out["local_date"] == "2025-12-23"]["days_to_holiday"] == 2).all()
    assert out["period"].between(1, 48).all()


def test_lags_never_use_the_last_48_hours():
    df = add_calendar(make_hh(), pd.Series(pd.to_datetime(["2024-01-01"])))
    out = add_lags(df)
    t = out.index[24 * 48]  # a timestamp well inside the sample
    assert out.loc[t, "lag_2d"] == df.loc[t - pd.Timedelta(days=2), "nd"]
    assert out.loc[t, "lag_7d"] == df.loc[t - pd.Timedelta(days=7), "nd"]
    # the D-2 daily mean must equal the mean of the local day two days earlier
    d2 = out.loc[t, "local_date"] - pd.Timedelta(days=2)
    assert out.loc[t, "mean_d2"] == pytest.approx(df["nd"][out["local_date"] == d2].mean())
    # changing demand in the last 48h must not change any lag feature at t
    df2 = df.copy()
    df2.loc[t - pd.Timedelta(hours=47.5): t, "nd"] += 10_000
    out2 = add_lags(df2)
    lag_cols = ["lag_2d", "lag_7d", "lag_14d", "mean_same_period_3w"]
    assert out.loc[t, lag_cols].equals(out2.loc[t, lag_cols])


def test_first_days_have_missing_lags():
    out = add_lags(add_calendar(make_hh(), pd.Series(pd.to_datetime(["2024-01-01"]))))
    assert out["lag_7d"].iloc[: 7 * 48].isna().all()
    assert out["lag_7d"].iloc[7 * 48:].notna().all()


def test_weather_features():
    out = add_weather(make_hh(days=3))
    assert (out["heating_degrees"] >= 0).all() and (out["cooling_degrees"] >= 0).all()
    row = out.iloc[0]
    assert row["solar_potential_mw"] == pytest.approx(20000 * row["radiation_wm2"] / 1000)


def test_build_features_has_all_model_columns():
    out = build_features(make_hh(days=25), pd.Series(pd.to_datetime(["2024-03-29"])))
    assert set(FEATURES_ALL).issubset(out.columns)
    assert out.dropna(subset=FEATURES_ALL).shape[0] > 0


def test_metrics():
    y, p = np.array([100.0, 200.0]), np.array([110.0, 180.0])
    assert mae(y, p) == 15
    assert mape(y, p) == pytest.approx(10.0)
