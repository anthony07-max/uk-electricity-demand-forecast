"""Train and evaluate day-ahead demand models.

- Baselines: same half hour 2 days ago (naive, the latest value available day-ahead) and same half hour last week (seasonal naive).
- LightGBM with calendar + lag features, and LightGBM with weather added.
- Expanding-window time-series cross-validation: test on each of 2022, 2023, 2024 and 2025, training on everything before.
- Final hold-out: train 2019-2025, test 2026 (1 Jan to the latest published date). Compared with NESO's own day-ahead peak forecast.
- Every run is appended to experiments/runs.jsonl; the final model is saved to models/.
"""
from datetime import datetime, timezone
from pathlib import Path
import json
import subprocess

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from features import FEATURES_ALL, FEATURES_NO_WEATHER, TARGET

ROOT = Path(__file__).resolve().parents[1]
PROC, MODELS, EXP = ROOT / "data" / "processed", ROOT / "models", ROOT / "experiments"
PARAMS = dict(n_estimators=1500, learning_rate=0.03, num_leaves=63, min_child_samples=40,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
              random_state=42, verbose=-1)
CV_YEARS = [2022, 2023, 2024, 2025]
HOLDOUT_YEAR = 2026


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def mape(y, p):
    return float(np.mean(np.abs((y - p) / y)) * 100)


def metrics(y, p):
    return {"mae_mw": round(mae(y, p), 1), "mape_pct": round(mape(y, p), 3)}


def fit_lgbm(train, features):
    m = lgb.LGBMRegressor(**PARAMS)
    m.fit(train[features], train[TARGET])
    return m


def predict_all(train, test):
    """Return a DataFrame of predictions from every model for the test rows."""
    preds = pd.DataFrame({"actual": test[TARGET], "naive_2d": test["lag_2d"],
                          "seasonal_naive_7d": test["lag_7d"]}, index=test.index)
    m_cal = fit_lgbm(train, FEATURES_NO_WEATHER)
    preds["lgbm_calendar_lags"] = m_cal.predict(test[FEATURES_NO_WEATHER])
    m_all = fit_lgbm(train, FEATURES_ALL)
    preds["lgbm_with_weather"] = m_all.predict(test[FEATURES_ALL])
    return preds, m_all


MODEL_COLS = ["naive_2d", "seasonal_naive_7d", "lgbm_calendar_lags", "lgbm_with_weather"]


def neso_peak_forecasts() -> pd.DataFrame:
    """NESO day-ahead forecast of each day's peak: the highest 'peak' (P) cardinal point, 1 day ahead."""
    f = pd.read_csv(ROOT / "data" / "raw" / "neso_day_ahead_forecasts.csv")
    f = f[(f["DAYSAHEAD"] == 1) & (f["CP_TYPE"] == "P")]
    f["TARGETDATE"] = pd.to_datetime(f["TARGETDATE"])
    # if a day was forecast more than once keep the latest issue
    f = f.sort_values("FORECAST_TIMESTAMP")
    last_issue = f.groupby("TARGETDATE")["FORECAST_TIMESTAMP"].transform("max")
    f = f[f["FORECAST_TIMESTAMP"] == last_issue]
    return f.groupby("TARGETDATE")["FORECASTDEMAND"].max().rename("neso_peak_forecast").to_frame()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def main():
    MODELS.mkdir(exist_ok=True)
    EXP.mkdir(exist_ok=True)
    df = pd.read_csv(PROC / "features.csv", parse_dates=["ts_utc", "local_date"]).set_index("ts_utc")
    df = df.dropna(subset=FEATURES_ALL + [TARGET])
    year = df["local_date"].dt.year

    # ---- time-series cross-validation ----
    cv_rows = []
    for y in CV_YEARS:
        train, test = df[year < y], df[year == y]
        preds, _ = predict_all(train, test)
        for mcol in MODEL_COLS:
            cv_rows.append({"test_year": y, "model": mcol, "n_train": len(train), "n_test": len(test),
                            **metrics(preds["actual"].values, preds[mcol].values)})
        print(f"fold {y}: " + ", ".join(f"{r['model']} {r['mape_pct']:.2f}%" for r in cv_rows[-4:]))
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(PROC / "cv_results.csv", index=False)
    cv_summary = cv.groupby("model")[["mae_mw", "mape_pct"]].mean().round(3).loc[MODEL_COLS]
    print(cv_summary)

    # ---- hold-out: 2026 ----
    train, test = df[year < HOLDOUT_YEAR], df[year == HOLDOUT_YEAR]
    preds, final_model = predict_all(train, test)
    preds["local_date"] = test["local_date"]
    preds["period"] = test["period"]
    preds.to_csv(PROC / "holdout_predictions.csv")
    # small file used by the Streamlit what-if tool and the CI smoke test
    test[["local_date", TARGET] + FEATURES_ALL].round(3).to_csv(PROC / "holdout_features.csv")
    holdout = {m: metrics(preds["actual"].values, preds[m].values) for m in MODEL_COLS}

    # daily peak comparison with NESO's own day-ahead forecast
    daily = preds.groupby("local_date").agg(actual_peak=("actual", "max"),
                                            model_peak=("lgbm_with_weather", "max"),
                                            seasonal_naive_peak=("seasonal_naive_7d", "max"))
    daily = daily.join(neso_peak_forecasts(), how="inner")
    daily.to_csv(PROC / "holdout_daily_peaks.csv")
    peak = {k: metrics(daily["actual_peak"].values, daily[c].values)
            for k, c in [("lgbm_with_weather", "model_peak"), ("neso_day_ahead", "neso_peak_forecast"),
                         ("seasonal_naive_7d", "seasonal_naive_peak")]}
    peak["n_days"] = int(len(daily))

    # feature importance (gain)
    imp = pd.DataFrame({"feature": FEATURES_ALL,
                        "gain": final_model.booster_.feature_importance("gain")})
    imp["share"] = imp["gain"] / imp["gain"].sum()
    imp.sort_values("share", ascending=False).to_csv(PROC / "feature_importance.csv", index=False)

    joblib.dump({"model": final_model, "features": FEATURES_ALL, "target": TARGET,
                 "trained_to": str(train["local_date"].max().date()), "params": PARAMS},
                MODELS / "lgbm_demand_day_ahead.joblib")

    run = {"run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": git_commit(),
           "model": "LGBMRegressor", "params": PARAMS, "features": FEATURES_ALL,
           "cv_years": CV_YEARS, "cv_mean": cv_summary.reset_index().to_dict("records"),
           "holdout_period": [str(test["local_date"].min().date()), str(test["local_date"].max().date())],
           "holdout": holdout, "holdout_daily_peak": peak}
    with open(EXP / "runs.jsonl", "a") as fh:
        fh.write(json.dumps(run) + "\n")
    (PROC / "metrics.json").write_text(json.dumps(run, indent=2))
    print(json.dumps({"holdout": holdout, "peak": peak}, indent=2))


if __name__ == "__main__":
    main()
