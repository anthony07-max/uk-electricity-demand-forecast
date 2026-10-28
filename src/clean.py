"""Tidy the raw NESO demand files, weather and bank holidays into data/processed/.

Output: data/processed/halfhourly.csv - one row per settlement period (30 minutes), indexed by UTC start time.
"""
from pathlib import Path
import glob
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
KEEP = ["ND", "TSD", "ENGLAND_WALES_DEMAND", "EMBEDDED_WIND_GENERATION", "EMBEDDED_WIND_CAPACITY",
        "EMBEDDED_SOLAR_GENERATION", "EMBEDDED_SOLAR_CAPACITY"]


def settlement_to_utc(dates: pd.Series, periods: pd.Series) -> pd.Series:
    """Convert GB settlement date + period (1-46/48/50, local clock) to the UTC start of the half hour.

    Period 1 starts at local midnight. On clock-change days the day has 46 or 50 periods, which
    this handles by anchoring at local midnight in UTC and adding 30 minutes per period.
    """
    midnight_local = pd.to_datetime(dates).dt.tz_localize("Europe/London")
    return (midnight_local.dt.tz_convert("UTC") + pd.to_timedelta((periods - 1) * 30, unit="min"))


def parse_settlement_date(s: pd.Series) -> pd.Series:
    """NESO files use three date styles over the years: 2025-01-01, 01-JAN-2019 and 31-Dec-23."""
    s = s.astype(str).str.strip()
    iso = s.str.match(r"^\d{4}-\d{2}-\d{2}$")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out[iso] = pd.to_datetime(s[iso], format="%Y-%m-%d")
    rest = s[~iso].str.title()
    long_year = rest.str.match(r"^\d{2}-[A-Za-z]{3}-\d{4}$")
    out[rest.index[long_year]] = pd.to_datetime(rest[long_year], format="%d-%b-%Y")
    out[rest.index[~long_year]] = pd.to_datetime(rest[~long_year], format="%d-%b-%y")
    if out.isna().any():
        raise ValueError(f"unparsed dates: {s[out.isna()].unique()[:5]}")
    return out


def load_demand() -> pd.DataFrame:
    frames = []
    for f in sorted(glob.glob(str(RAW / "demanddata_*.csv"))):
        d = pd.read_csv(f)
        if "FORECAST_ACTUAL_INDICATOR" in d:  # current-year file can contain forecast rows
            d = d[d["FORECAST_ACTUAL_INDICATOR"].fillna("A") == "A"]
        d["date"] = parse_settlement_date(d["SETTLEMENT_DATE"])
        frames.append(d[["date", "SETTLEMENT_PERIOD"] + KEEP])
    d = pd.concat(frames, ignore_index=True)
    d["ts_utc"] = settlement_to_utc(d["date"], d["SETTLEMENT_PERIOD"])
    d = d.drop_duplicates("ts_utc", keep="last").set_index("ts_utc").sort_index()
    d.columns = [c.lower() for c in d.columns]
    return d


def load_weather() -> pd.DataFrame:
    frames = []
    for f in sorted(RAW.glob("weather_*.json")):
        h = json.loads(f.read_text())["hourly"]
        w = pd.DataFrame(h)
        w["time"] = pd.to_datetime(w["time"]).dt.tz_localize("UTC")
        frames.append(w.set_index("time"))
    w = sum(frames) / len(frames)  # equal-weight average of the six cities
    w = w.rename(columns={"temperature_2m": "temp_c", "shortwave_radiation": "radiation_wm2",
                          "wind_speed_10m": "wind_kmh", "cloud_cover": "cloud_pct"})
    # hourly -> half-hourly by linear interpolation
    w = w.resample("30min").asfreq().interpolate(limit=1)
    return w


def load_holidays() -> pd.DataFrame:
    ev = json.loads((RAW / "bank_holidays.json").read_text())["england-and-wales"]["events"]
    return pd.DataFrame({"date": pd.to_datetime([e["date"] for e in ev]), "holiday": [e["title"] for e in ev]})


def main():
    PROC.mkdir(parents=True, exist_ok=True)
    d = load_demand()
    w = load_weather()
    df = d.join(w, how="left")
    hol = load_holidays()
    hol.to_csv(PROC / "bank_holidays.csv", index=False)
    df.index.name = "ts_utc"
    df.to_csv(PROC / "halfhourly.csv")
    per_day = df.groupby("date").size()
    print(f"{len(df):,} half-hours from {df.index.min()} to {df.index.max()}")
    print("days:", len(per_day), "period counts:", per_day.value_counts().to_dict())
    print("missing weather rows:", int(df["temp_c"].isna().sum()), "| ND==0 rows:", int((df["nd"] <= 0).sum()))


if __name__ == "__main__":
    main()
