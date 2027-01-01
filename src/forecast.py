"""End-to-end Retail Sales & Demand Forecasting Pipeline.

Future Interns — Machine Learning Task 1 (FUTURE_ML_01)

Steps:
1. Load, clean, and audit data/sales_data.csv
2. Aggregate daily total & category-level sales series
3. Engineer time-based, cyclical, holiday, lag, and rolling features
4. Compare 5 forecasting models on a strict chronological 92-day test split
   (2026-10-01 to 2026-12-31) with zero data leakage:
   - Seasonal Naive (7-day lag)
   - Holt-Winters Exponential Smoothing
   - SARIMAX (1,1,1)(1,1,1,7) with exogenous holiday/promo regressors
   - Random Forest Regressor (recursive multi-step)
   - Gradient Boosting Regressor (recursive multi-step)
5. Perform residual & error breakdown by month, day of week, and category
6. Generate a 180-day (6-month) forward forecast (90-day + 6-month horizons)
   with 80% and 95% confidence intervals -> outputs/future_forecast.csv
7. Export 6 high-resolution business-friendly figures -> outputs/figures/
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX

from generate_data import get_holiday_dates

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "sales_data.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"

TEST_START = pd.Timestamp("2026-10-01")
TEST_END = pd.Timestamp("2026-12-31")
FORECAST_HORIZON_DAYS = 180  # Covers both 90-day and 6-month horizons

# Consistent executive visual theme
PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "coral": "#E05A47",
    "amber": "#E69F00",
    "slate": "#5C6B73",
    "purple": "#6B4E71",
    "green": "#2E8B57",
    "light_gray": "#F0F2F5",
}


def configure_plots() -> None:
    """Apply a clean, executive Matplotlib / Seaborn theme."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CCCCCC",
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E0E0E0",
            "grid.alpha": 0.45,
            "grid.linestyle": "--",
            "font.family": "DejaVu Sans",
        }
    )


# ---------------------------------------------------------------------------
# 1. Data Loading, Cleaning & Auditing
# ---------------------------------------------------------------------------
def load_and_clean_data(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw CSV, perform data quality checks, and return clean DataFrame."""
    df = pd.read_csv(path)
    raw_rows = len(df)

    # Parse dates & sort chronologically
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    bad_dates = int(df["date"].isna().sum())
    df = df.dropna(subset=["date"]).copy()

    # Check missing values & duplicates
    missing_before = int(df.isna().sum().sum())
    dupes_removed = int(df.duplicated(subset=["date", "store_id", "category"]).sum())
    df = df.drop_duplicates(subset=["date", "store_id", "category"]).copy()

    # Enforce valid numeric ranges
    negative_rev = int((df["sales_revenue"] < 0).sum())
    df = df[df["sales_revenue"] >= 0].copy()

    # Sort cleanly
    df = df.sort_values(["date", "store_id", "category"]).reset_index(drop=True)

    # IQR outlier audit on daily aggregate revenue (inspect, DO NOT drop legitimate peaks)
    daily_rev = df.groupby("date")["sales_revenue"].sum()
    q1, q3 = daily_rev.quantile(0.25), daily_rev.quantile(0.75)
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    lower_fence = q1 - 1.5 * iqr
    holiday_dates = set(df.loc[df["is_holiday"] == 1, "date"].unique())
    outlier_dates = daily_rev[(daily_rev > upper_fence) | (daily_rev < lower_fence)]
    holiday_outliers = sum(1 for d in outlier_dates.index if d in holiday_dates)

    audit = {
        "raw_rows": raw_rows,
        "clean_rows": len(df),
        "bad_dates": bad_dates,
        "missing_values": missing_before,
        "duplicates_removed": dupes_removed,
        "negative_revenue_rows": negative_rev,
        "iqr_upper_fence": float(upper_fence),
        "iqr_lower_fence": float(lower_fence),
        "outlier_days_total": int(len(outlier_dates)),
        "outlier_days_holiday": int(holiday_outliers),
        "date_min": df["date"].min().strftime("%Y-%m-%d"),
        "date_max": df["date"].max().strftime("%Y-%m-%d"),
        "total_revenue": float(df["sales_revenue"].sum()),
        "total_units": int(df["units_sold"].sum()),
        "n_stores": int(df["store_id"].nunique()),
        "n_categories": int(df["category"].nunique()),
    }
    return df, audit


def aggregate_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate store-category records into a clean daily business series."""
    daily = (
        df.groupby("date", as_index=False)
        .agg(
            sales_revenue=("sales_revenue", "sum"),
            units_sold=("units_sold", "sum"),
            footfall=("footfall", "sum"),
            is_holiday=("is_holiday", "max"),
            promo_share=("is_promotion", "mean"),
            avg_discount=("discount_pct", "mean"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    # Mark key Black Friday / Cyber Monday peak window
    daily["is_bfcm_window"] = (
        (daily["date"].dt.month == 11)
        & (daily["date"].dt.day >= 22)
        & (daily["date"].dt.day <= 30)
        & (daily["is_holiday"] == 1)
    ).astype(int)
    daily["is_pre_christmas"] = (
        (daily["date"].dt.month == 12)
        & (daily["date"].dt.day >= 18)
        & (daily["date"].dt.day <= 24)
    ).astype(int)
    daily["is_weekend"] = (daily["date"].dt.dayofweek >= 5).astype(int)
    return daily


# ---------------------------------------------------------------------------
# 2. Feature Engineering (Zero Data Leakage)
# ---------------------------------------------------------------------------
FEATURE_COLS = [
    "year",
    "month",
    "quarter",
    "day",
    "day_of_week",
    "day_of_year",
    "is_weekend",
    "is_month_start",
    "is_month_end",
    "is_holiday",
    "is_bfcm_window",
    "is_pre_christmas",
    "promo_share",
    "month_sin",
    "month_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "time_idx",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_mean_28",
    "rolling_std_28",
]


def add_calendar_features(df: pd.DataFrame, origin_date: pd.Timestamp) -> pd.DataFrame:
    """Attach purely calendar-based & cyclical features (safe for future dates)."""
    out = df.copy()
    d = out["date"]
    out["year"] = d.dt.year
    out["month"] = d.dt.month
    out["quarter"] = d.dt.quarter
    out["day"] = d.dt.day
    out["day_of_week"] = d.dt.dayofweek
    out["day_of_year"] = d.dt.dayofyear
    out["is_weekend"] = (d.dt.dayofweek >= 5).astype(int)
    out["is_month_start"] = d.dt.is_month_start.astype(int)
    out["is_month_end"] = d.dt.is_month_end.astype(int)

    # Cyclical encodings
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12.0)
    out["dow_sin"] = np.sin(2 * np.pi * out["day_of_week"] / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out["day_of_week"] / 7.0)
    out["doy_sin"] = np.sin(2 * np.pi * out["day_of_year"] / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * out["day_of_year"] / 365.25)
    out["time_idx"] = (d - origin_date).dt.days
    return out


def build_lag_features(df: pd.DataFrame, target_col: str = "sales_revenue") -> pd.DataFrame:
    """Compute leak-free lag and shifted rolling features on target history."""
    out = df.copy()
    s = out[target_col]
    out["lag_1"] = s.shift(1)
    out["lag_7"] = s.shift(7)
    out["lag_14"] = s.shift(14)
    out["lag_28"] = s.shift(28)

    shifted = s.shift(1)
    out["rolling_mean_7"] = shifted.rolling(window=7).mean()
    out["rolling_std_7"] = shifted.rolling(window=7).std()
    out["rolling_mean_28"] = shifted.rolling(window=28).mean()
    out["rolling_std_28"] = shifted.rolling(window=28).std()
    return out


def recursive_ml_forecast(
    model: Any,
    history_df: pd.DataFrame,
    future_calendar_df: pd.DataFrame,
    origin_date: pd.Timestamp,
) -> np.ndarray:
    """Generate true multi-step recursive predictions without target leakage.

    Each predicted day is appended to the rolling buffer so subsequent days
    only see past predictions (never future actuals).
    """
    buffer_vals = history_df["sales_revenue"].tolist()
    preds: list[float] = []

    cal = add_calendar_features(future_calendar_df, origin_date).reset_index(drop=True)

    for i in range(len(cal)):
        row = cal.iloc[i].to_dict()
        row["lag_1"] = buffer_vals[-1]
        row["lag_7"] = buffer_vals[-7]
        row["lag_14"] = buffer_vals[-14]
        row["lag_28"] = buffer_vals[-28]
        row["rolling_mean_7"] = float(np.mean(buffer_vals[-7:]))
        row["rolling_std_7"] = float(np.std(buffer_vals[-7:], ddof=1))
        row["rolling_mean_28"] = float(np.mean(buffer_vals[-28:]))
        row["rolling_std_28"] = float(np.std(buffer_vals[-28:], ddof=1))

        X_step = pd.DataFrame([row])[FEATURE_COLS]
        yhat = float(max(0.0, model.predict(X_step)[0]))
        preds.append(yhat)
        buffer_vals.append(yhat)

    return np.array(preds)


# ---------------------------------------------------------------------------
# 3. Evaluation Metrics
# ---------------------------------------------------------------------------
def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, name: str) -> dict[str, Any]:
    """Return MAE, RMSE, MAPE (%), and R² metrics."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-6))) * 100.0)
    r2 = float(r2_score(y_true, y_pred))
    return {"Model": name, "MAE": mae, "RMSE": rmse, "MAPE_pct": mape, "R2": r2}


# ---------------------------------------------------------------------------
# 4. Future Calendar Builder
# ---------------------------------------------------------------------------
def build_future_calendar(start_date: pd.Timestamp, horizon_days: int, hist_daily: pd.DataFrame) -> pd.DataFrame:
    """Create exogenous calendar rows for the forward forecast horizon."""
    future_dates = pd.date_range(start_date, periods=horizon_days, freq="D")
    years = sorted(future_dates.year.unique().tolist())
    holidays = get_holiday_dates(years)

    # Expected baseline promo share per month from historical averages
    monthly_promo = hist_daily.groupby(hist_daily["date"].dt.month)["promo_share"].mean().to_dict()

    rows = []
    for d in future_dates:
        is_hol = int(d in holidays)
        is_bfcm = int((d.month == 11) and (22 <= d.day <= 30) and is_hol == 1)
        is_pre_xmas = int((d.month == 12) and (18 <= d.day <= 24))
        rows.append(
            {
                "date": d,
                "is_holiday": is_hol,
                "is_bfcm_window": is_bfcm,
                "is_pre_christmas": is_pre_xmas,
                "is_weekend": int(d.dayofweek >= 5),
                "promo_share": float(monthly_promo.get(d.month, 0.11)),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Modeling & Benchmarking
# ---------------------------------------------------------------------------
def train_and_evaluate_models(
    daily: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Train all 5 models, evaluate on TEST_START..TEST_END, and return artifacts."""
    origin_date = daily["date"].min()
    train_df = daily[daily["date"] < TEST_START].copy().reset_index(drop=True)
    test_df = daily[(daily["date"] >= TEST_START) & (daily["date"] <= TEST_END)].copy().reset_index(drop=True)

    # Build ML training matrix (strictly from train_df)
    train_feat = add_calendar_features(train_df, origin_date)
    train_feat = build_lag_features(train_feat).dropna().reset_index(drop=True)
    X_train = train_feat[FEATURE_COLS]
    y_train = train_feat["sales_revenue"]

    test_cal = test_df[["date", "is_holiday", "is_bfcm_window", "is_pre_christmas", "is_weekend", "promo_share"]].copy()
    y_test = test_df["sales_revenue"].to_numpy()
    n_test = len(test_df)

    # Model 1: Seasonal Naive Baseline (repeat last 7 days cyclically)
    last_week = train_df["sales_revenue"].iloc[-7:].to_numpy()
    preds_naive = np.resize(last_week, n_test)

    # Model 2: Holt-Winters Exponential Smoothing
    y_train_ts = train_df.set_index("date")["sales_revenue"].asfreq("D")
    hw_model = ExponentialSmoothing(
        y_train_ts,
        trend="add",
        seasonal="mul",
        seasonal_periods=7,
        initialization_method="estimated",
    ).fit(optimized=True)
    preds_hw = hw_model.forecast(n_test).to_numpy()

    # Model 3: SARIMAX with exogenous holiday/promo regressors
    exog_cols = ["is_holiday", "is_bfcm_window", "is_pre_christmas", "promo_share"]
    exog_train = train_df.set_index("date")[exog_cols].asfreq("D")
    exog_test = test_df.set_index("date")[exog_cols].asfreq("D")

    sarimax_model = SARIMAX(
        y_train_ts,
        exog=exog_train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False, maxiter=150)
    sarimax_fc = sarimax_model.get_forecast(steps=n_test, exog=exog_test)
    preds_sarimax = np.maximum(0.0, sarimax_fc.predicted_mean.to_numpy())

    # Model 4: Random Forest Regressor
    rf_model = RandomForestRegressor(
        n_estimators=300,
        max_depth=14,
        min_samples_leaf=2,
        random_state=SEED,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)
    preds_rf = recursive_ml_forecast(rf_model, train_df, test_cal, origin_date)

    # Model 5: Gradient Boosting Regressor
    gbr_model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        min_samples_leaf=3,
        subsample=0.85,
        random_state=SEED,
    )
    gbr_model.fit(X_train, y_train)
    preds_gbr = recursive_ml_forecast(gbr_model, train_df, test_cal, origin_date)

    # Evaluate all models
    metrics_rows = [
        evaluate_predictions(y_test, preds_naive, "Seasonal Naive (7d)"),
        evaluate_predictions(y_test, preds_hw, "Holt-Winters ETS"),
        evaluate_predictions(y_test, preds_sarimax, "SARIMAX (1,1,1)(1,1,1,7)"),
        evaluate_predictions(y_test, preds_rf, "Random Forest"),
        evaluate_predictions(y_test, preds_gbr, "Gradient Boosting"),
    ]
    metrics_df = pd.DataFrame(metrics_rows).sort_values("RMSE").reset_index(drop=True)

    # Collect test predictions
    preds_df = test_df[["date", "sales_revenue", "is_holiday", "is_weekend"]].copy()
    preds_df["actual"] = y_test
    preds_df["Seasonal Naive (7d)"] = preds_naive
    preds_df["Holt-Winters ETS"] = preds_hw
    preds_df["SARIMAX (1,1,1)(1,1,1,7)"] = preds_sarimax
    preds_df["Random Forest"] = preds_rf
    preds_df["Gradient Boosting"] = preds_gbr

    # Feature importance from GBR & RF (averaged normalized view saved in bundle)
    feat_imp = pd.DataFrame(
        {
            "feature": FEATURE_COLS,
            "gbr_importance": gbr_model.feature_importances_,
            "rf_importance": rf_model.feature_importances_,
        }
    ).sort_values("gbr_importance", ascending=False)

    # ------------------------------------------------------------------
    # Refit best approach on FULL historical data for 180-day forecast
    # ------------------------------------------------------------------
    full_feat = add_calendar_features(daily, origin_date)
    full_feat = build_lag_features(full_feat).dropna().reset_index(drop=True)
    X_full = full_feat[FEATURE_COLS]
    y_full = full_feat["sales_revenue"]

    future_start = daily["date"].max() + pd.Timedelta(days=1)
    future_cal = build_future_calendar(future_start, FORECAST_HORIZON_DAYS, daily)

    best_model_name = str(metrics_df.iloc[0]["Model"])
    best_test_preds = preds_df[best_model_name].to_numpy()
    test_residuals = y_test - best_test_preds
    residual_std = float(np.std(test_residuals, ddof=1))

    # Generate forward predictions from top ML + SARIMAX models
    gbr_full = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        min_samples_leaf=3,
        subsample=0.85,
        random_state=SEED,
    ).fit(X_full, y_full)
    fc_gbr = recursive_ml_forecast(gbr_full, daily, future_cal, origin_date)

    y_full_ts = daily.set_index("date")["sales_revenue"].asfreq("D")
    exog_full = daily.set_index("date")[exog_cols].asfreq("D")
    exog_future = future_cal.set_index("date")[exog_cols].asfreq("D")

    sarimax_full = SARIMAX(
        y_full_ts,
        exog=exog_full,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False, maxiter=150)
    sarimax_future_fc = sarimax_full.get_forecast(steps=FORECAST_HORIZON_DAYS, exog=exog_future)
    fc_sarimax = np.maximum(0.0, sarimax_future_fc.predicted_mean.to_numpy())

    rf_full = RandomForestRegressor(
        n_estimators=300,
        max_depth=14,
        min_samples_leaf=2,
        random_state=SEED,
        n_jobs=-1,
    ).fit(X_full, y_full)
    fc_rf = recursive_ml_forecast(rf_full, daily, future_cal, origin_date)

    # Select winning model for primary forecast output
    fc_map = {
        "Gradient Boosting": fc_gbr,
        "Random Forest": fc_rf,
        "SARIMAX (1,1,1)(1,1,1,7)": fc_sarimax,
    }
    if best_model_name in fc_map:
        primary_fc = fc_map[best_model_name]
        primary_label = best_model_name
    else:
        primary_fc = fc_gbr
        primary_label = "Gradient Boosting"

    # Horizon-scaled confidence bands (mild sqrt growth reflects increasing uncertainty)
    horizon_days = np.arange(1, FORECAST_HORIZON_DAYS + 1)
    scale_factor = 1.0 + 0.35 * np.sqrt(horizon_days / 30.0)
    margin_80 = 1.2816 * residual_std * scale_factor
    margin_95 = 1.9600 * residual_std * scale_factor

    future_df = pd.DataFrame(
        {
            "date": future_cal["date"].dt.strftime("%Y-%m-%d"),
            "horizon_day": horizon_days,
            "forecast_model": primary_label,
            "predicted_sales": np.round(primary_fc, 2),
            "lower_80": np.round(np.maximum(0.0, primary_fc - margin_80), 2),
            "upper_80": np.round(primary_fc + margin_80, 2),
            "lower_95": np.round(np.maximum(0.0, primary_fc - margin_95), 2),
            "upper_95": np.round(primary_fc + margin_95, 2),
            "sarimax_benchmark": np.round(fc_sarimax, 2),
            "rf_benchmark": np.round(fc_rf, 2),
            "is_holiday": future_cal["is_holiday"].to_numpy(),
            "is_weekend": future_cal["is_weekend"].to_numpy(),
        }
    )

    artifacts = {
        "best_model_name": primary_label,
        "residual_std": residual_std,
        "train_end": train_df["date"].max().strftime("%Y-%m-%d"),
        "test_start": TEST_START.strftime("%Y-%m-%d"),
        "test_end": TEST_END.strftime("%Y-%m-%d"),
        "train_days": len(train_df),
        "test_days": n_test,
        "gbr_model": gbr_model,
        "sarimax_model": sarimax_model,
        "hw_model": hw_model,
    }

    return metrics_df, preds_df, artifacts, future_df


# ---------------------------------------------------------------------------
# 6. Business-Friendly Visualizations
# ---------------------------------------------------------------------------
def format_currency_k(ax: plt.Axes, axis: str = "y") -> None:
    """Format axis ticks cleanly as $XXk."""
    fmt = mtick.FuncFormatter(lambda x, _: f"${x/1e3:,.0f}k")
    if axis == "y":
        ax.yaxis.set_major_formatter(fmt)
    else:
        ax.xaxis.set_major_formatter(fmt)


def plot_trend_and_seasonality(daily: pd.DataFrame, out_path: Path) -> None:
    """Figure 1: Historical sales trend & weekly seasonal decomposition."""
    ts = daily.set_index("date")["sales_revenue"].asfreq("D")
    decomp = seasonal_decompose(ts, model="additive", period=7, extrapolate_trend="freq")

    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
    fig.suptitle("Historical Daily Retail Sales & Seasonal Decomposition (2024–2026)", fontsize=15, fontweight="bold", y=0.98)

    axes[0].plot(ts.index, ts.values, color=PALETTE["navy"], linewidth=0.9, alpha=0.65, label="Daily Sales")
    axes[0].plot(ts.index, ts.rolling(30).mean(), color=PALETTE["coral"], linewidth=2.0, label="30-Day Moving Avg")
    axes[0].set_ylabel("Observed ($)")
    axes[0].legend(loc="upper left")
    format_currency_k(axes[0])

    axes[1].plot(decomp.trend.index, decomp.trend.values, color=PALETTE["teal"], linewidth=1.8)
    axes[1].set_ylabel("Trend ($)")
    format_currency_k(axes[1])

    # Highlight seasonal component over last 60 days inside a zoomed inset note
    axes[2].plot(decomp.seasonal.index, decomp.seasonal.values, color=PALETTE["amber"], linewidth=0.7)
    axes[2].set_ylabel("Weekly Seasonal")
    format_currency_k(axes[2])

    axes[3].plot(decomp.resid.index, decomp.resid.values, color=PALETTE["slate"], linewidth=0.75, alpha=0.8)
    axes[3].axhline(0, color="#333333", linewidth=0.9, linestyle="--")
    axes[3].set_ylabel("Residual ($)")
    axes[3].set_xlabel("Date")
    format_currency_k(axes[3])
    axes[3].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axes[3].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_actual_vs_predicted(preds_df: pd.DataFrame, metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 2: Actual vs Predicted comparison across the 92-day test window."""
    fig, ax = plt.subplots(figsize=(13.5, 6.2))

    dates = preds_df["date"]
    ax.plot(dates, preds_df["actual"], color=PALETTE["navy"], linewidth=2.3, label="Actual Sales", zorder=5)

    model_styles = [
        ("Gradient Boosting", PALETTE["coral"], "-", 1.9),
        ("Random Forest", PALETTE["teal"], "--", 1.7),
        ("SARIMAX (1,1,1)(1,1,1,7)", PALETTE["amber"], "-.", 1.6),
        ("Holt-Winters ETS", PALETTE["purple"], ":", 1.5),
    ]
    for m_name, color, ls, lw in model_styles:
        row = metrics_df.loc[metrics_df["Model"] == m_name].iloc[0]
        label = f"{m_name}  (MAPE: {row['MAPE_pct']:.1f}%, R²: {row['R2']:.3f})"
        ax.plot(dates, preds_df[m_name], color=color, linestyle=ls, linewidth=lw, alpha=0.9, label=label)

    # Mark holiday spikes subtly
    hol_dates = preds_df.loc[preds_df["is_holiday"] == 1, "date"]
    for i, hd in enumerate(hol_dates):
        ax.axvline(hd, color="#CCCCCC", linestyle=":", linewidth=1.0, zorder=1, label="Holiday / Peak Event" if i == 0 else None)

    ax.set_title("Test Period Forecast Comparison: Actual vs. Predicted Sales (Q4 2026)", fontsize=14, fontweight="bold", pad=12)
    ax.set_ylabel("Daily Revenue ($)")
    ax.set_xlabel("Date")
    format_currency_k(ax)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.legend(loc="upper left", fontsize=9.5, ncol=1)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_residual_analysis(preds_df: pd.DataFrame, best_model: str, out_path: Path) -> None:
    """Figure 3: 4-panel residual & error breakdown for the winning model."""
    df_r = preds_df.copy()
    df_r["residual"] = df_r["actual"] - df_r[best_model]
    df_r["abs_pct_err"] = np.abs(df_r["residual"] / df_r["actual"]) * 100.0
    df_r["month_name"] = df_r["date"].dt.strftime("%b %Y")
    df_r["dow_name"] = df_r["date"].dt.day_name().str[:3]
    dow_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9))
    fig.suptitle(f"Error & Residual Analysis — {best_model} (Test Set: Oct–Dec 2026)", fontsize=14.5, fontweight="bold", y=0.98)

    # Panel A: Residuals over time
    ax = axes[0, 0]
    ax.axhline(0, color="#333333", linestyle="--", linewidth=1.1)
    ax.scatter(df_r["date"], df_r["residual"], color=PALETTE["navy"], alpha=0.75, s=36, edgecolor="white", linewidth=0.4)
    ax.plot(df_r["date"], df_r["residual"], color=PALETTE["teal"], alpha=0.45, linewidth=1.0)
    ax.set_title("Residuals Over Time (Actual − Predicted)")
    ax.set_ylabel("Residual ($)")
    format_currency_k(ax)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))

    # Panel B: Residual distribution
    ax = axes[0, 1]
    sns.histplot(df_r["residual"], kde=True, bins=22, color=PALETTE["teal"], alpha=0.6, ax=ax)
    ax.axvline(0, color=PALETTE["coral"], linestyle="--", linewidth=1.4, label="Zero Error")
    ax.axvline(df_r["residual"].mean(), color=PALETTE["navy"], linestyle="-", linewidth=1.4, label=f"Mean: ${df_r['residual'].mean():,.0f}")
    ax.set_title("Residual Distribution")
    ax.set_xlabel("Residual ($)")
    ax.set_ylabel("Frequency (Days)")
    format_currency_k(ax, axis="x")
    ax.legend(fontsize=9)

    # Panel C: Monthly MAPE & MAE breakdown
    ax = axes[1, 0]
    month_order = ["Oct 2026", "Nov 2026", "Dec 2026"]
    monthly_err = df_r.groupby("month_name")["abs_pct_err"].mean().reindex(month_order)
    bars = ax.bar(monthly_err.index, monthly_err.values, color=[PALETTE["teal"], PALETTE["amber"], PALETTE["coral"]], width=0.58)
    for bar, val in zip(bars, monthly_err.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.25, f"{val:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=10)
    ax.set_title("Mean Absolute Percentage Error (MAPE) by Month")
    ax.set_ylabel("MAPE (%)")
    ax.set_ylim(0, max(monthly_err.values) * 1.28)

    # Panel D: Day-of-Week MAPE breakdown
    ax = axes[1, 1]
    dow_err = df_r.groupby("dow_name")["abs_pct_err"].mean().reindex(dow_order)
    colors = [PALETTE["navy"] if d not in ("Sat", "Sun") else PALETTE["coral"] for d in dow_order]
    bars = ax.bar(dow_err.index, dow_err.values, color=colors, width=0.62)
    for bar, val in zip(bars, dow_err.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_title("MAPE by Day of Week (Weekend Highlighted)")
    ax.set_ylabel("MAPE (%)")
    ax.set_ylim(0, max(dow_err.values) * 1.28)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_future_forecast(daily: pd.DataFrame, future_df: pd.DataFrame, best_model: str, out_path: Path) -> None:
    """Figure 4: 180-day (6-month) forward forecast with 80% and 95% confidence bands."""
    hist_tail = daily[daily["date"] >= pd.Timestamp("2026-07-01")].copy()
    fc = future_df.copy()
    fc["date"] = pd.to_datetime(fc["date"])

    fig, ax = plt.subplots(figsize=(14, 6.2))
    ax.plot(hist_tail["date"], hist_tail["sales_revenue"], color=PALETTE["navy"], linewidth=1.8, label="Historical Sales (2026 H2)")
    ax.plot(fc["date"], fc["predicted_sales"], color=PALETTE["coral"], linewidth=2.1, label=f"Forward Forecast ({best_model})")
    ax.fill_between(fc["date"], fc["lower_95"], fc["upper_95"], color=PALETTE["coral"], alpha=0.14, label="95% Confidence Interval")
    ax.fill_between(fc["date"], fc["lower_80"], fc["upper_80"], color=PALETTE["coral"], alpha=0.25, label="80% Confidence Interval")

    # Vertical markers for forecast start & 90-day milestone
    fc_start = fc["date"].min()
    day_90 = fc["date"].iloc[89]
    ax.axvline(fc_start, color="#333333", linestyle="--", linewidth=1.3, label="Forecast Start (Jan 1, 2027)")
    ax.axvline(day_90, color=PALETTE["teal"], linestyle="-.", linewidth=1.3, label="90-Day Horizon (Mar 31, 2027)")

    # Annotate 90-day & 180-day revenue totals
    rev_90 = fc.iloc[:90]["predicted_sales"].sum() / 1e6
    rev_180 = fc["predicted_sales"].sum() / 1e6
    ax.text(
        fc_start + pd.Timedelta(days=6),
        ax.get_ylim()[1] * 0.90 if ax.get_ylim()[1] > 0 else fc["upper_95"].max() * 0.90,
        f"90-Day Projected:\n${rev_90:.2f}M\n\n6-Month Projected:\n${rev_180:.2f}M",
        fontsize=9.5,
        fontweight="bold",
        color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
        va="top",
    )

    ax.set_title("Forward Retail Sales Forecast: Next 90 Days & 6-Month Outlook (Jan–Jun 2027)", fontsize=14, fontweight="bold", pad=12)
    ax.set_ylabel("Daily Revenue ($)")
    ax.set_xlabel("Date")
    format_currency_k(ax)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(loc="upper right", fontsize=9.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_category_breakdown(raw_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 5: Category-level demand share, seasonality heatmap, and annual growth."""
    df_c = raw_df.copy()
    df_c["month"] = df_c["date"].dt.month
    df_c["year"] = df_c["date"].dt.year

    fig = plt.figure(figsize=(14.5, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.45], wspace=0.25)

    # Panel A: Total revenue by category & year (grouped horizontal/vertical bar)
    ax1 = fig.add_subplot(gs[0])
    cat_yr = df_c.groupby(["category", "year"])["sales_revenue"].sum().unstack() / 1e6
    cat_order = cat_yr.sum(axis=1).sort_values(ascending=True).index
    cat_yr = cat_yr.reindex(cat_order)
    cat_yr.plot(kind="barh", ax=ax1, color=[PALETTE["slate"], PALETTE["teal"], PALETTE["navy"]], width=0.72)
    ax1.set_title("Annual Revenue by Category ($M)")
    ax1.set_xlabel("Revenue ($ Millions)")
    ax1.set_ylabel("")
    ax1.legend(title="Year", loc="lower right", fontsize=9)

    # Panel B: Monthly seasonality index heatmap (category mean = 1.00)
    ax2 = fig.add_subplot(gs[1])
    cat_month = df_c.groupby(["category", "month"])["sales_revenue"].sum().unstack()
    cat_month_idx = cat_month.div(cat_month.mean(axis=1), axis=0)
    cat_month_idx = cat_month_idx.reindex(cat_order[::-1])
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    cat_month_idx.columns = month_labels

    sns.heatmap(
        cat_month_idx,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        linewidths=0.6,
        cbar_kws={"label": "Seasonality Index (1.00 = Avg Month)"},
        ax=ax2,
    )
    ax2.set_title("Category Demand Seasonality Index & Peak Periods")
    ax2.set_xlabel("Month")
    ax2.set_ylabel("")

    fig.suptitle("Category-Level Revenue Growth & Peak Seasonality (2024–2026)", fontsize=14.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 6: Executive comparison of model accuracy metrics (MAPE & R²)."""
    df_m = metrics_df.sort_values("MAPE_pct", ascending=True).copy()
    colors = [PALETTE["coral"] if i == 0 else PALETTE["navy"] for i in range(len(df_m))]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    fig.suptitle("Forecasting Model Benchmark — Test Set Performance (Q4 2026)", fontsize=14, fontweight="bold", y=1.02)

    # MAPE (lower is better)
    ax = axes[0]
    bars = ax.barh(df_m["Model"][::-1], df_m["MAPE_pct"][::-1], color=colors[::-1], height=0.58)
    for bar, val in zip(bars, df_m["MAPE_pct"][::-1]):
        ax.text(val + 0.3, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontweight="bold", fontsize=9.5)
    ax.set_title("MAPE (%) — Lower is Better")
    ax.set_xlabel("Mean Absolute Percentage Error (%)")
    ax.set_xlim(0, df_m["MAPE_pct"].max() * 1.24)

    # R² (higher is better)
    df_r2 = metrics_df.sort_values("R2", ascending=True).copy()
    colors_r2 = [PALETTE["teal"] if m == df_m.iloc[0]["Model"] else PALETTE["slate"] for m in df_r2["Model"]]
    ax = axes[1]
    bars = ax.barh(df_r2["Model"], df_r2["R2"], color=colors_r2, height=0.58)
    for bar, val in zip(bars, df_r2["R2"]):
        x_pos = max(val, 0) + 0.02
        ax.text(x_pos, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontweight="bold", fontsize=9.5)
    ax.axvline(0, color="#333333", linewidth=0.9)
    ax.set_title("R² Score — Higher is Better")
    ax.set_xlabel("Coefficient of Determination (R²)")
    ax.set_xlim(min(0, df_r2["R2"].min() - 0.15), 1.08)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def main() -> None:
    configure_plots()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=== 1. Loading & Cleaning Data ===")
    raw_df, audit = load_and_clean_data(DATA_PATH)
    for k, v in audit.items():
        print(f"  {k}: {v}")

    daily = aggregate_daily(raw_df)
    print(f"\nAggregated daily rows: {len(daily):,} ({daily['date'].min().date()} to {daily['date'].max().date()})")

    print("\n=== 2. Training & Benchmarking 5 Forecasting Models ===")
    metrics_df, preds_df, artifacts, future_df = train_and_evaluate_models(daily)
    metrics_path = OUTPUT_DIR / "model_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(metrics_df.to_string(index=False))

    # Save test predictions for transparency
    preds_df.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    # Save 180-day future forecast
    fc_path = OUTPUT_DIR / "future_forecast.csv"
    future_df.to_csv(fc_path, index=False)
    print(f"\nSaved forward forecast ({len(future_df)} days) to {fc_path}")
    print(f"Best model selected for forward forecast: {artifacts['best_model_name']}")

    # Monthly error breakdown
    best_name = artifacts["best_model_name"]
    err_df = preds_df.copy()
    err_df["abs_err"] = (err_df["actual"] - err_df[best_name]).abs()
    err_df["ape"] = err_df["abs_err"] / err_df["actual"] * 100.0
    err_df["month"] = err_df["date"].dt.strftime("%Y-%m")
    monthly_breakdown = err_df.groupby("month").agg(
        actual_total=("actual", "sum"),
        pred_total=(best_name, "sum"),
        mae=("abs_err", "mean"),
        mape_pct=("ape", "mean"),
    )
    print("\n=== 3. Monthly Test Error Breakdown ===")
    print(monthly_breakdown.round(2).to_string())

    # Future monthly summary
    fc_sum = future_df.copy()
    fc_sum["month"] = pd.to_datetime(fc_sum["date"]).dt.strftime("%Y-%m")
    fc_monthly = fc_sum.groupby("month").agg(
        days=("predicted_sales", "count"),
        projected_revenue=("predicted_sales", "sum"),
        lower_95_total=("lower_95", "sum"),
        upper_95_total=("upper_95", "sum"),
    )
    print("\n=== 4. Projected Monthly Revenue (Jan–Jun 2027) ===")
    print(fc_monthly.round(2).to_string())
    print(f"\n  90-Day Total (Jan–Mar 2027): ${future_df.iloc[:90]['predicted_sales'].sum():,.2f}")
    print(f"  180-Day Total (Jan–Jun 2027): ${future_df['predicted_sales'].sum():,.2f}")

    # Generate visualizations
    print("\n=== 5. Generating High-Resolution Figures ===")
    plot_trend_and_seasonality(daily, FIGURES_DIR / "01_sales_trend_seasonality.png")
    plot_actual_vs_predicted(preds_df, metrics_df, FIGURES_DIR / "02_actual_vs_predicted.png")
    plot_residual_analysis(preds_df, best_name, FIGURES_DIR / "03_residual_error_analysis.png")
    plot_future_forecast(daily, future_df, best_name, FIGURES_DIR / "04_future_forecast.png")
    plot_category_breakdown(raw_df, FIGURES_DIR / "05_category_demand_breakdown.png")
    plot_model_comparison(metrics_df, FIGURES_DIR / "06_model_comparison.png")
    print(f"Saved 6 figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
