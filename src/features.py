"""Feature engineering for day-ahead half-hourly demand forecasting.

Information rule: NESO publishes its day-ahead forecast at about 09:00 on day D-1. At that point the
latest known outturn is from the early morning of D-1, so every demand lag here comes from day D-2 or
earlier (at least 48 hours before the target half hour). Weather uses the actual (reanalysis) value
for the target time, which stands in for a perfect weather forecast (see README limitations).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
TARGET = "nd"

CALENDAR = ["period", "hour_local", "dow", "month", "doy", "is_weekend", "is_holiday",
            "is_xmas_period", "days_to_holiday", "days_since_holiday"]
LAGS = ["lag_2d", "lag_7d", "lag_14d", "mean_d2", "max_d2", "mean_same_period_3w"]
WEATHER = ["temp_c", "temp_24h_mean", "heating_degrees", "cooling_degrees", "radiation_wm2",
           "solar_potential_mw", "wind_kmh", "cloud_pct", "embedded_solar_capacity", "embedded_wind_capacity"]
FEATURES_NO_WEATHER = CALENDAR + LAGS
FEATURES_ALL = CALENDAR + LAGS + WEATHER


def add_calendar(df: pd.DataFrame, holidays: pd.Series) -> pd.DataFrame:
    """Calendar features in UK local time. `holidays` is a Series of bank-holiday dates."""
    out = df.copy()
    local = out.index.tz_convert("Europe/London")
    out["local_date"] = local.normalize().tz_localize(None)
    out["hour_local"] = local.hour + local.minute / 60
    out["period"] = (local.hour * 2 + local.minute // 30 + 1).astype(int)  # 1..48 by clock time
    out["dow"] = local.dayofweek
    out["month"] = local.month
    out["doy"] = local.dayofyear
    out["is_weekend"] = (out["dow"] >= 5).astype(int)
    hol = pd.to_datetime(pd.Series(holidays)).dt.normalize()
    out["is_holiday"] = out["local_date"].isin(set(hol)).astype(int)
    md = local.month * 100 + local.day
    out["is_xmas_period"] = ((md >= 1224) | (md <= 102)).astype(int)
    hol_sorted = np.sort(hol.unique().astype("datetime64[ns]"))
    dates = out["local_date"].values.astype("datetime64[ns]")
    nxt = np.searchsorted(hol_sorted, dates, side="left")
    prv = np.searchsorted(hol_sorted, dates, side="right") - 1
    big = 30
    to_h = np.full(len(dates), big, dtype=float)
    ok = nxt < len(hol_sorted)
    to_h[ok] = (hol_sorted[nxt[ok]] - dates[ok]) / np.timedelta64(1, "D")
    since = np.full(len(dates), big, dtype=float)
    ok = prv >= 0
    since[ok] = (dates[ok] - hol_sorted[prv[ok]]) / np.timedelta64(1, "D")
    out["days_to_holiday"] = np.minimum(to_h, big)
    out["days_since_holiday"] = np.minimum(since, big)
    return out


def add_lags(df: pd.DataFrame, col: str = TARGET) -> pd.DataFrame:
    """Demand lags that are all at least 48 hours old (available at 09:00 the day before)."""
    out = df.copy()
    s = out[col]
    for name, days in [("lag_2d", 2), ("lag_7d", 7), ("lag_14d", 14)]:
        out[name] = s.shift(freq=f"{days}D").reindex(out.index)
    out["mean_same_period_3w"] = out[["lag_7d", "lag_14d"]].assign(
        lag_21d=s.shift(freq="21D").reindex(out.index)).mean(axis=1, skipna=False)
    # level of day D-2 (by local date)
    daily = s.groupby(out["local_date"]).agg(["mean", "max"])
    d2 = out["local_date"] - pd.Timedelta(days=2)
    out["mean_d2"] = d2.map(daily["mean"]).values
    out["max_d2"] = d2.map(daily["max"]).values
    return out


def add_weather(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["temp_24h_mean"] = out["temp_c"].rolling("24h").mean()
    out["heating_degrees"] = (15.5 - out["temp_c"]).clip(lower=0)
    out["cooling_degrees"] = (out["temp_c"] - 22).clip(lower=0)
    # rough embedded-solar potential: installed capacity (MW) x irradiance as a share of 1,000 W/m2
    out["solar_potential_mw"] = out["embedded_solar_capacity"] * out["radiation_wm2"] / 1000
    return out


def build_features(hh: pd.DataFrame, holidays: pd.Series) -> pd.DataFrame:
    df = add_calendar(hh, holidays)
    df = add_lags(df)
    df = add_weather(df)
    return df


def load_processed() -> tuple[pd.DataFrame, pd.Series]:
    hh = pd.read_csv(PROC / "halfhourly.csv", parse_dates=["ts_utc"]).set_index("ts_utc")
    hol = pd.read_csv(PROC / "bank_holidays.csv", parse_dates=["date"])["date"]
    return hh, hol


def main():
    hh, hol = load_processed()
    feats = build_features(hh, hol)
    feats.to_csv(PROC / "features.csv")
    print(f"features: {feats.shape}, rows with all features: {feats.dropna(subset=FEATURES_ALL).shape[0]:,}")


if __name__ == "__main__":
    main()
