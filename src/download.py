"""Download raw data into data/raw/.

Sources (all open):
- NESO Data Portal, Historic Demand Data (half-hourly national demand), NESO Open Data Licence
- NESO Data Portal, Historic Day Ahead Demand Forecasts (NESO's own forecasts, used as a benchmark)
- Open-Meteo Historical Weather API (ERA5 reanalysis), CC BY 4.0
- GOV.UK bank holidays (England and Wales), Open Government Licence v3.0
"""
from pathlib import Path
import json
import time

import requests

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
CKAN = "https://api.neso.energy/api/3/action/package_show?id={}"
YEARS = range(2019, 2027)
START, END = "2019-01-01", "2026-12-31"

# Six large cities spread across Great Britain; averaged with equal weights
CITIES = {
    "London": (51.5072, -0.1276),
    "Birmingham": (52.4862, -1.8904),
    "Manchester": (53.4808, -2.2426),
    "Leeds": (53.8008, -1.5491),
    "Glasgow": (55.8642, -4.2518),
    "Bristol": (51.4545, -2.5879),
}
WEATHER_VARS = "temperature_2m,shortwave_radiation,wind_speed_10m,cloud_cover"


def fetch(url, dest, **kw):
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=120, **kw)
            r.raise_for_status()
            dest.write_bytes(r.content)
            print(f"saved {dest.name} ({len(r.content)/1e6:.1f} MB)")
            return
        except requests.RequestException as e:
            print(f"retry {attempt+1}: {e}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed: {url}")


def neso_resources(package):
    return requests.get(CKAN.format(package), timeout=60).json()["result"]["resources"]


def main():
    RAW.mkdir(parents=True, exist_ok=True)

    # 1. Historic half-hourly demand, one CSV per year
    for res in neso_resources("historic-demand-data"):
        name = res["name"]
        if not name.startswith("Historic Demand Data"):
            continue
        year = int(name.split()[-1])
        if year in YEARS:
            fetch(res["url"], RAW / f"demanddata_{year}.csv")

    # 2. NESO's own historic day-ahead forecasts (benchmark)
    for res in neso_resources("1-day-ahead-demand-forecast"):
        if res["name"] == "Historic Day Ahead Demand Forecasts":
            fetch(res["url"], RAW / "neso_day_ahead_forecasts.csv")

    # 3. Weather (ERA5 reanalysis via Open-Meteo), hourly, UTC
    for city, (lat, lon) in CITIES.items():
        dest = RAW / f"weather_{city.lower()}.json"
        if dest.exists():
            print(f"exists {dest.name}")
            continue
        params = dict(latitude=lat, longitude=lon, start_date=START,
                      end_date=time.strftime("%Y-%m-%d", time.gmtime(time.time() - 7 * 86400)),
                      hourly=WEATHER_VARS, timezone="GMT")
        fetch("https://archive-api.open-meteo.com/v1/archive", dest, params=params)
        time.sleep(2)

    # 4. Bank holidays
    fetch("https://www.gov.uk/bank-holidays.json", RAW / "bank_holidays.json")


if __name__ == "__main__":
    main()
