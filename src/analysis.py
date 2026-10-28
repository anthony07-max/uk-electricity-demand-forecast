"""Exploratory statistics, model-evaluation charts and data/processed/key_findings.json."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC, CHARTS = ROOT / "data" / "processed", ROOT / "charts"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
NAMES = {"naive_2d": "Naive (same half-hour 2 days ago)", "seasonal_naive_7d": "Seasonal naive (same half-hour last week)",
         "lgbm_calendar_lags": "LightGBM: calendar + lags", "lgbm_with_weather": "LightGBM: + weather"}
COLORS = {"naive_2d": "#bbbbbb", "seasonal_naive_7d": "#888888", "lgbm_calendar_lags": "#6baed6", "lgbm_with_weather": "#08519c"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(CHARTS / name, bbox_inches="tight")
    plt.close(fig)


def main():
    CHARTS.mkdir(exist_ok=True)
    f = pd.read_csv(PROC / "features.csv", parse_dates=["ts_utc", "local_date"]).set_index("ts_utc")
    kf = {}

    # ---------- 1. long-run demand ----------
    daily = f.groupby("local_date").agg(nd_mean=("nd", "mean"), nd_peak=("nd", "max"), temp=("temp_c", "mean"),
                                         solar=("embedded_solar_generation", "mean"),
                                         solar_cap=("embedded_solar_capacity", "mean"),
                                         is_weekend=("is_weekend", "max"), is_holiday=("is_holiday", "max"),
                                         xmas=("is_xmas_period", "max"))
    daily["year"] = daily.index.year
    daily.round(2).to_csv(PROC / "daily.csv")
    yearly = daily.groupby("year").agg(nd_mean=("nd_mean", "mean"), nd_peak=("nd_peak", "max"),
                                       solar_cap=("solar_cap", "mean"), days=("nd_mean", "size"))
    yearly.to_csv(PROC / "yearly_summary.csv")
    full = yearly[yearly["days"] >= 365]
    kf["mean_nd_2019_mw"] = round(full.loc[2019, "nd_mean"])
    kf["mean_nd_2025_mw"] = round(full.loc[2025, "nd_mean"])
    kf["mean_nd_change_2019_2025_pct"] = round((full.loc[2025, "nd_mean"] / full.loc[2019, "nd_mean"] - 1) * 100, 1)
    kf["peak_nd_2019_mw"] = int(full.loc[2019, "nd_peak"])
    kf["peak_nd_2025_mw"] = int(full.loc[2025, "nd_peak"])
    kf["solar_capacity_2019_mw"] = round(full.loc[2019, "solar_cap"])
    kf["solar_capacity_2025_mw"] = round(full.loc[2025, "solar_cap"])
    r = f["nd"].idxmax()
    kf["max_half_hour"] = {"mw": int(f["nd"].max()), "local_time": str(r.tz_convert("Europe/London"))}
    r = f["nd"].idxmin()
    kf["min_half_hour"] = {"mw": int(f["nd"].min()), "local_time": str(r.tz_convert("Europe/London"))}

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(daily.index, daily["nd_mean"] / 1000, lw=0.6, color="#9ecae1", label="Daily mean")
    ax.plot(daily.index, daily["nd_mean"].rolling(365, center=True).mean() / 1000, color="#08519c", lw=2, label="365-day rolling mean")
    ax.set_ylabel("National demand (GW)")
    ax.set_title("GB national electricity demand, 2019 to 2026 (NESO)")
    ax.legend()
    save(fig, "01_demand_history.png")

    # ---------- 2. daily profiles: solar 'duck curve' ----------
    wk = f[(f["is_weekend"] == 0) & (f["is_holiday"] == 0)]
    prof = wk.groupby([wk["local_date"].dt.year.rename("year"), wk["month"], wk["period"]])["nd"].mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, month, label in [(axes[0], 1, "January weekdays"), (axes[1], 6, "June weekdays")]:
        for yr, c in [(2019, "#bdbdbd"), (2022, "#6baed6"), (2025, "#08519c")]:
            p = prof.loc[(yr, month)]
            ax.plot((p.index - 1) / 2, p.values / 1000, color=c, lw=2, label=str(yr))
        ax.set_title(label)
        ax.set_xlabel("Hour (UK clock time)")
        ax.set_xticks(range(0, 25, 3))
    axes[0].set_ylabel("Average national demand (GW)")
    axes[1].legend()
    fig.suptitle("Average daily demand shape: rooftop solar now carves out the summer midday")
    save(fig, "02_daily_profiles.png")
    june13_19 = prof.loc[(2019, 6, 27)]
    june13_25 = prof.loc[(2025, 6, 27)]
    june_evening_19 = prof.loc[(2019, 6)].loc[35:40].mean()
    june_evening_25 = prof.loc[(2025, 6)].loc[35:40].mean()
    kf["june_weekday_1300_mw"] = {"2019": round(june13_19), "2025": round(june13_25),
                                  "change_pct": round((june13_25 / june13_19 - 1) * 100, 1)}
    kf["june_weekday_1700_1959_mw"] = {"2019": round(june_evening_19), "2025": round(june_evening_25),
                                       "change_pct": round((june_evening_25 / june_evening_19 - 1) * 100, 1)}
    jan_peak_19, jan_peak_25 = prof.loc[(2019, 1)].max(), prof.loc[(2025, 1)].max()
    kf["jan_weekday_profile_peak_mw"] = {"2019": round(jan_peak_19), "2025": round(jan_peak_25)}

    # ---------- 3. temperature sensitivity ----------
    norm = daily[(daily["is_weekend"] == 0) & (daily["is_holiday"] == 0) & (daily["xmas"] == 0)
                 & (daily["year"].between(2023, 2025))]
    cold = norm[norm["temp"] < 14]
    slope, intercept = np.polyfit(cold["temp"], cold["nd_mean"], 1)
    kf["heating_sensitivity_mw_per_degC"] = round(-slope)
    kf["heating_sensitivity_note"] = "weekday daily mean ND vs 6-city mean temperature, days under 14C, 2023-2025"
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sc = ax.scatter(norm["temp"], norm["nd_mean"] / 1000, s=8, c=norm.index.month, cmap="twilight", alpha=0.8)
    xs = np.linspace(cold["temp"].min(), 14, 50)
    ax.plot(xs, (slope * xs + intercept) / 1000, color="crimson", lw=2,
            label=f"Below 14°C: about {-slope:,.0f} MW more per 1°C colder")
    ax.set_xlabel("Daily mean temperature, average of 6 GB cities (°C)")
    ax.set_ylabel("Daily mean national demand (GW)")
    ax.set_title("Cold days drive demand (weekdays, 2023-2025)")
    ax.legend(loc="upper right")
    fig.colorbar(sc, ax=ax, label="Month")
    save(fig, "03_temperature_vs_demand.png")

    # ---------- 4. CV results ----------
    cv = pd.read_csv(PROC / "cv_results.csv")
    piv = cv.pivot(index="test_year", columns="model", values="mape_pct")[list(NAMES)]
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.2
    for i, m in enumerate(NAMES):
        ax.bar(piv.index + (i - 1.5) * w, piv[m], w, label=NAMES[m], color=COLORS[m])
    ax.set_ylabel("MAPE (%)")
    ax.set_xlabel("Test year (model trained on all earlier years)")
    ax.set_title("Expanding-window cross-validation: day-ahead half-hourly MAPE")
    ax.set_xticks(piv.index)
    ax.legend(fontsize=8)
    save(fig, "04_cv_mape.png")
    cvm = cv.groupby("model")[["mae_mw", "mape_pct"]].mean()
    kf["cv_mean"] = {m: {"mae_mw": round(cvm.loc[m, "mae_mw"]), "mape_pct": round(cvm.loc[m, "mape_pct"], 2)} for m in NAMES}

    # ---------- 5. hold-out examples ----------
    hp = pd.read_csv(PROC / "holdout_predictions.csv", parse_dates=["ts_utc", "local_date"]).set_index("ts_utc")
    met = json.loads((PROC / "metrics.json").read_text())
    kf["holdout_period"] = met["holdout_period"]
    kf["holdout"] = met["holdout"]
    kf["holdout_daily_peak"] = met["holdout_daily_peak"]
    best = met["holdout"]["lgbm_with_weather"]["mape_pct"]
    sn = met["holdout"]["seasonal_naive_7d"]["mape_pct"]
    kf["holdout_improvement_vs_seasonal_naive_pct"] = round((1 - best / sn) * 100, 1)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5))
    for ax, start, title in [(axes[0], "2026-01-12", "Winter week (12-18 Jan 2026)"),
                             (axes[1], "2026-06-15", "Summer week (15-21 Jun 2026)")]:
        s = hp[(hp["local_date"] >= start) & (hp["local_date"] < pd.Timestamp(start) + pd.Timedelta(days=7))]
        x = s.index.tz_convert("Europe/London")
        ax.plot(x, s["actual"] / 1000, color="black", lw=1.6, label="Actual")
        ax.plot(x, s["lgbm_with_weather"] / 1000, color=COLORS["lgbm_with_weather"], lw=1.3, label="LightGBM + weather")
        ax.plot(x, s["seasonal_naive_7d"] / 1000, color="#999999", lw=1, ls="--", label="Same time last week")
        ax.set_title(title)
        ax.set_ylabel("GW")
    axes[0].legend(ncol=3, fontsize=8)
    fig.suptitle("Hold-out forecasts (model never saw 2026)")
    save(fig, "05_holdout_weeks.png")

    # ---------- 6. feature importance ----------
    imp = pd.read_csv(PROC / "feature_importance.csv").head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(imp["feature"], imp["share"] * 100, color="#08519c")
    ax.set_xlabel("Share of total split gain (%)")
    ax.set_title("What the final model relies on (top 15 features)")
    save(fig, "06_feature_importance.png")
    kf["top_features"] = pd.read_csv(PROC / "feature_importance.csv").head(5)[["feature", "share"]].round(3).to_dict("records")

    # ---------- 7. error by hour and month ----------
    hp["ape"] = (hp["lgbm_with_weather"] - hp["actual"]).abs() / hp["actual"] * 100
    by_hour = hp.groupby(hp.index.tz_convert("Europe/London").hour)["ape"].mean()
    by_month = hp.groupby(hp["local_date"].dt.month)["ape"].mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].bar(by_hour.index, by_hour.values, color="#6baed6")
    axes[0].set_xlabel("Hour (UK clock time)")
    axes[0].set_ylabel("MAPE (%)")
    axes[0].set_title("Hold-out error by hour")
    axes[1].bar(by_month.index, by_month.values, color="#6baed6")
    axes[1].set_xlabel("Month (2026)")
    axes[1].set_title("Hold-out error by month")
    save(fig, "07_error_by_hour_month.png")
    kf["holdout_mape_by_hour_worst"] = {int(k): round(v, 2) for k, v in by_hour.nlargest(3).items()}
    kf["holdout_mape_by_hour_best"] = {int(k): round(v, 2) for k, v in by_hour.nsmallest(3).items()}
    kf["holdout_mape_by_month"] = {int(k): round(v, 2) for k, v in by_month.items()}
    worst_days = hp.groupby("local_date")["ape"].mean().nlargest(5)
    kf["holdout_worst_days"] = {str(k.date()): round(v, 2) for k, v in worst_days.items()}

    # ---------- 8. NESO benchmark ----------
    dp = pd.read_csv(PROC / "holdout_daily_peaks.csv", parse_dates=["local_date"]).set_index("local_date")
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(dp.index, dp["actual_peak"] / 1000, color="black", lw=1.4, label="Actual daily peak")
    ax.plot(dp.index, dp["neso_peak_forecast"] / 1000, color="#e6550d", lw=1, label="NESO day-ahead forecast")
    ax.plot(dp.index, dp["model_peak"] / 1000, color="#08519c", lw=1, label="This model (LightGBM + weather)")
    pk = met["holdout_daily_peak"]
    ax.set_title(f"Daily peak demand, 2026: NESO MAPE {pk['neso_day_ahead']['mape_pct']:.2f}% vs this model "
                 f"{pk['lgbm_with_weather']['mape_pct']:.2f}% ({pk['n_days']} days)")
    ax.set_ylabel("GW")
    ax.legend(fontsize=8)
    save(fig, "08_neso_peak_benchmark.png")
    dp["neso_ape"] = (dp["neso_peak_forecast"] - dp["actual_peak"]).abs() / dp["actual_peak"]
    dp["model_ape"] = (dp["model_peak"] - dp["actual_peak"]).abs() / dp["actual_peak"]
    kf["days_model_beats_neso_on_peak_pct"] = round((dp["model_ape"] < dp["neso_ape"]).mean() * 100, 1)

    (PROC / "key_findings.json").write_text(json.dumps(kf, indent=2))
    print(json.dumps(kf, indent=2))


if __name__ == "__main__":
    main()
