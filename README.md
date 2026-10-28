# GB electricity demand: day-ahead forecasting with LightGBM

A machine-learning project that forecasts **Great Britain's half-hourly national electricity demand one day ahead**, using open data
from the **NESO Data Portal**, weather from **Open-Meteo** and **GOV.UK** bank holidays. It follows a full forecasting workflow:
leakage-safe feature engineering, naive and seasonal baselines, expanding-window time-series cross-validation, a 2026 hold-out,
a benchmark against **NESO's own published day-ahead forecast**, experiment logging, a saved model, pytest tests, GitHub Actions CI and a Streamlit app.

Author: Anthony Adusei-Poku ([@anthony07-max](https://github.com/anthony07-max))

![Hold-out forecasts](charts/05_holdout_weeks.png)

## Results (NESO data from 1 Jan 2019 to 7 Oct 2026)

| Model (day-ahead, half-hourly) | CV mean MAPE, 2022-2025 | 2026 hold-out MAPE | 2026 hold-out MAE |
|---|---|---|---|
| Naive: same half hour 2 days ago | 10.40% | 11.16% | 2,652 MW |
| Seasonal naive: same half hour last week | 7.96% | 8.57% | 2,087 MW |
| LightGBM: calendar + demand lags | 5.52% | 6.48% | 1,524 MW |
| **LightGBM: + weather** | **3.50%** | **3.87%** | **900 MW** |

1. **The model more than halves the error of the standard baseline.** On 2026 data it never saw (1 Jan to 7 Oct, 13,438 half hours),
   LightGBM with weather had a MAPE of **3.87%** (MAE 900 MW) against **8.57%** for "same time last week", a **55% reduction**.
   It won in every cross-validation year (2022: 3.86%, 2023: 3.08%, 2024: 3.26%, 2025: 3.80%).
2. **Weather is worth the effort.** Adding temperature, sunshine, wind and cloud to the calendar-and-lags model cut the hold-out MAPE
   from 6.48% to 3.87%. Below about 14°C, weekday demand rises by about **850 MW for every 1°C colder** (2023-2025).
3. **NESO's professional forecast is still better at the daily peak.** On 279 days in 2026, NESO's day-ahead forecast of the daily peak
   had a MAPE of **1.89%** (MAE 588 MW) against **2.23%** (685 MW) for this model, which beat NESO on 41.6% of days. This is despite
   this model being given the actual weather (a perfect weather forecast), which NESO does not have. It is an honest benchmark: a good
   open-data model gets within touching distance of the operator, but not past it.
4. **Rooftop solar is reshaping demand, and that is where the model struggles.** On an average June weekday, national demand at 13:00
   fell **27.8%** from 2019 to 2025 (29.4 GW to 21.2 GW), against 16.6% for 17:00-20:00, as embedded solar capacity grew from about
   12.8 GW to 20.8 GW. The model's 2026 error is highest at midday (7.2% at 13:00) and lowest in the evening (2.3% at 20:00), and its
   worst days were sunny summer days such as Thu 2 Jul 2026 (13.4%), when midday demand came in 4 to 5 GW below the forecast.
5. **Demand is falling overall.** Average national demand fell **10.9%**, from 29,358 MW in 2019 to 26,158 MW in 2025. Peaks fall
   more slowly: the highest half hour in the data is **47,382 MW at 17:00 on Mon 5 Jan 2026** (a cold snap), and the lowest is
   **12,626 MW at 13:00 on Sun 24 May 2026** (a sunny Sunday lunchtime).

| | |
|---|---|
| ![](charts/01_demand_history.png) | ![](charts/02_daily_profiles.png) |
| ![](charts/03_temperature_vs_demand.png) | ![](charts/04_cv_mape.png) |
| ![](charts/06_feature_importance.png) | ![](charts/07_error_by_hour_month.png) |

![](charts/08_neso_peak_benchmark.png)

## Method
- **Target:** NESO *National Demand* (ND), in MW per 30-minute settlement period. ND is the transmission-level generation requirement,
  so it falls when embedded (rooftop and small-scale) solar and wind are generating.
- **Timestamps:** settlement periods are in UK clock time (46 periods on the spring clock-change day, 50 in autumn). Each is converted
  to a UTC start time, so the series is a clean 30-minute grid. Calendar features use UK local time.
- **No look-ahead (leakage):** NESO publishes its day-ahead forecast at about 09:00 the day before. To be comparable, every demand lag
  is **at least 48 hours old**: same half hour 2, 7 and 14 days earlier, the average of the same half hour over the last 3 weeks, and the
  mean and peak of day D-2. A unit test checks that changing the last 48 hours of demand does not change any lag feature.
- **Features (26):** calendar (half hour, weekday, month, day of year, weekend, bank holiday, Christmas period, days to and from the
  nearest bank holiday); demand lags (above); weather (temperature, 24-hour mean temperature, heating and cooling degrees, solar
  irradiance, wind, cloud); embedded solar and wind capacity, plus a "solar potential" term (capacity x irradiance).
- **Weather:** hourly ERA5 reanalysis for six cities (London, Birmingham, Manchester, Leeds, Glasgow, Bristol), averaged with
  equal weights and interpolated to 30 minutes.
- **Validation:** expanding-window cross-validation. Each of 2022, 2023, 2024 and 2025 is tested by a model trained on all earlier
  years. The final model is trained on 2019-2025 and tested on 2026, which was not used for any choices.
- **Model:** LightGBM regressor (1,500 trees, learning rate 0.03, 63 leaves). Metrics are MAPE and MAE.
- **Experiment tracking:** each training run appends parameters, features, CV and hold-out metrics and the git commit to
  `experiments/runs.jsonl`. The latest run is also in `data/processed/metrics.json`.
- **NESO benchmark:** for each 2026 day, the highest "peak" cardinal point in NESO's latest 1-day-ahead forecast is compared with
  the actual daily maximum of ND, and with the maximum of this model's 48 half-hourly forecasts.

## Limitations
- **Perfect weather.** The model uses observed weather for the target day. A real day-ahead forecast would use a weather forecast,
  so real-world error would be higher. This gives the model an advantage over NESO, which makes NESO's win on peaks more convincing.
- **Six-city weather average.** Embedded solar is concentrated in the south and in rural areas, so a simple city average misses
  where the panels are. Weighting by solar capacity or population would probably help the midday error.
- **Embedded generation is estimated.** NESO's embedded solar and wind figures are modelled estimates rather than metered values.
- **2020 is unusual.** COVID-19 lockdowns cut demand in spring 2020. That year is in the training data for every fold and is not removed.
- **Peaks are only one benchmark.** NESO publishes cardinal points (peaks and troughs) rather than a full half-hourly forecast in this
  archive, so the like-for-like comparison is on daily peaks only.
- The 2026 hold-out covers 1 Jan to 7 Oct (the latest data published when this was run), so it has no late-autumn or December data.

## Data sources and licences
- [NESO Data Portal: Historic Demand Data](https://www.neso.energy/data-portal/historic-demand-data), 2019-2026 half-hourly, via the
  CKAN API at `api.neso.energy`. [NESO Open Data Licence](https://www.neso.energy/data-portal/ngeso-open-licence).
- [NESO Data Portal: 1 Day Ahead Demand Forecast](https://www.neso.energy/data-portal/1-day-ahead-demand-forecast), "Historic Day Ahead
  Demand Forecasts" archive. NESO Open Data Licence.
- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (ERA5 reanalysis, Copernicus/ECMWF).
  Weather data by [Open-Meteo.com](https://open-meteo.com/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [GOV.UK bank holidays](https://www.gov.uk/bank-holidays.json) (England and Wales), Open Government Licence v3.0.

Raw data is not committed. `src/download.py` fetches it again (about 30 MB).

## Project structure
```
src/download.py      # NESO demand + NESO day-ahead forecasts (CKAN API), Open-Meteo weather, bank holidays -> data/raw/
src/clean.py         # parse three NESO date styles, settlement periods -> UTC, join weather -> halfhourly.csv
src/features.py      # calendar, 48h+ demand lags, weather features
src/train.py         # baselines, LightGBM, time-series CV, 2026 hold-out, NESO benchmark, saved model, experiment log
src/analysis.py      # charts and key_findings.json
app/streamlit_app.py # dashboard and a temperature what-if tool
tests/               # pytest: date parsing, clock changes, leakage checks, features, metrics
experiments/runs.jsonl
models/lgbm_demand_day_ahead.joblib
.github/workflows/ci.yml  # runs the tests and checks the saved model beats the baseline
```

## How to run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_pipeline.sh                    # download, clean, features, train (about 1 minute), charts
pytest -q
streamlit run app/streamlit_app.py   # dashboard at http://localhost:8501
```
