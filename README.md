# Retail Sales & Demand Forecasting for Businesses

**Future Interns — Machine Learning Task 1 (`FUTURE_ML_01`)**

An end-to-end, business-ready retail demand forecasting solution built to support **inventory replenishment**, **workforce scheduling**, and **revenue budgeting**. Using 3 full years of daily multi-store, multi-category retail sales data (**2024–2026**), the pipeline benchmarks 5 statistical and machine learning models under a strict **zero-leakage chronological evaluation**, performs granular residual diagnostics, and exports **90-day and 6-month forward forecasts** with confidence bands.

---

## 1. Business Problem

Retail businesses face a constant trade-off between **stockouts** (lost revenue and poor customer experience) and **overstocking** (tied-up working capital, storage fees, and markdowns). Naive averages and prior-week rules break down during weekend surges, seasonal shifts, and major holiday events like **Black Friday**, **Cyber Monday**, and **Christmas**.

This project delivers:
- Accurate daily and monthly revenue forecasts with **uncertainty intervals** (`80%` and `95%` confidence bands).
- Clear **model comparison** between classical time-series models and feature-engineered tree ensembles.
- Actionable **category-level seasonality insights** and peak-period planning recommendations.

---

## 2. Dataset Overview

Generated reproducibly via [`src/generate_data.py`](src/generate_data.py) (`SEED = 42`) and saved to [`data/sales_data.csv`](data/sales_data.csv).

| Attribute | Value |
| :--- | :--- |
| **Time Span** | `2024-01-01` to `2026-12-31` (1,096 days, 3 full years) |
| **Granularity** | Daily × Store × Product Category |
| **Total Records** | `27,400` rows |
| **Stores / Regions** | 5 stores (`STR_01`–`STR_05`) across North, South, East, West, Central |
| **Product Categories** | Electronics, Apparel, Home & Kitchen, Groceries, Beauty & Personal Care |
| **Total Revenue** | **\$126,187,998.57** (`2,430,992` units sold) |
| **Missing / Duplicate Rows** | `0` missing values, `0` duplicate keys, `0` negative revenue rows |
| **Key Features** | `date`, `store_id`, `region`, `category`, `units_sold`, `unit_price`, `discount_pct`, `is_promotion`, `is_holiday`, `sales_revenue`, `footfall` |

> **Outlier Audit Note:** An IQR check on daily total revenue flagged **36 statistical outlier days**, of which **21 occur on major retail holidays** (e.g., Black Friday, Cyber Monday, Christmas Eve). These were intentionally **retained** rather than dropped because they represent genuine peak business demand.

---

## 3. Methodology

1. **Data Cleaning & EDA** — Date parsing, schema/range checks, duplicate key audit, IQR outlier inspection, and additive weekly seasonal decomposition.
2. **Leak-Free Feature Engineering** (28 features):
   - **Calendar & Cyclical:** `year`, `month`, `quarter`, `day`, `day_of_week`, `day_of_year`, `is_weekend`, `is_month_start`, `is_month_end`, `sin`/`cos` encodings for month, weekday, and day-of-year.
   - **Business Events:** `is_holiday`, `is_bfcm_window` (Black Friday / Cyber Monday), `is_pre_christmas`, `promo_share`.
   - **Lag & Shifted Rolling Stats:** `lag_1`, `lag_7`, `lag_14`, `lag_28`, `rolling_mean_7`, `rolling_std_7`, `rolling_mean_28`, `rolling_std_28` (strictly computed on `shift(1)` history).
3. **Chronological Train/Test Split (No Leakage):**
   - **Train:** `2024-01-01` – `2026-09-30` (1,004 days; 976 effective rows after lag warmup)
   - **Test:** `2026-10-01` – `2026-12-31` (**92 days**, spanning Q4 Black Friday & Christmas peaks)
   - ML models perform **true recursive multi-step forecasting**: each predicted day feeds into subsequent lags/rolling windows without peeking at actual future sales.
4. **Confidence Intervals:** Forward forecast bands (`80%` and `95%`) are calibrated from out-of-sample test residuals and scaled mildly with horizon distance (`sqrt(horizon_day / 30)`) to reflect increasing uncertainty further into the future.

---

## 4. Model Comparison (Q4 2026 Holdout — 92 Days)

| Model | MAE (\$) | RMSE (\$) | MAPE (%) | R² |
| :--- | ---: | ---: | ---: | ---: |
| **Gradient Boosting** *(Winner)* | **\$15,926.70** | **\$21,218.80** | **8.70%** | **0.807** |
| Random Forest | \$21,094.63 | \$29,837.18 | 11.22% | 0.618 |
| SARIMAX `(1,1,1)(1,1,1,7)` | \$32,143.39 | \$41,617.27 | 17.65% | 0.257 |
| Seasonal Naive (7-day lag) | \$42,043.41 | \$58,308.96 | 22.24% | -0.458 |
| Holt-Winters ETS (weekly) | \$46,579.74 | \$62,966.59 | 24.90% | -0.701 |

*Why Gradient Boosting won:* It combines nonlinear trend/calendar interactions (annual Q4 seasonality + holiday flags) with weekly lag momentum. Classical weekly-only baselines (`Seasonal Naive`, `Holt-Winters ETS`) cannot anticipate Q4 annual demand shifts and therefore under-predict November and December.

---

## 5. Monthly Error & Forward Revenue Outlook

### Winning Model (`Gradient Boosting`) Test-Set Breakdown by Month
| Month | Actual Total | Predicted Total | MAE (\$) | MAPE (%) |
| :--- | ---: | ---: | ---: | ---: |
| **Oct 2026** | \$4,002,891 | \$4,044,629 | \$2,490 | **1.72%** |
| **Nov 2026** | \$5,280,634 | \$4,671,184 | \$20,315 | 11.40% |
| **Dec 2026** | \$5,760,807 | \$4,988,227 | \$25,116 | 13.06% |

### Forward Revenue Forecast — Jan to Jun 2027 (`outputs/future_forecast.csv`)
- **90-Day Horizon (Jan 1 – Mar 31, 2027):** **\$13.19M** projected revenue
- **6-Month Horizon (Jan 1 – Jun 30, 2027):** **\$27.77M** projected revenue

| Month | Days | Projected Revenue | 95% CI Lower | 95% CI Upper |
| :--- | ---: | ---: | ---: | ---: |
| **2027-01** | 31 | \$4,403,228 | \$3,232,163 | \$5,574,294 |
| **2027-02** | 28 | \$4,105,107 | \$2,888,358 | \$5,321,855 |
| **2027-03** | 31 | \$4,684,450 | \$3,221,314 | \$6,147,587 |
| **2027-04** | 30 | \$4,778,273 | \$3,268,037 | \$6,288,509 |
| **2027-05** | 31 | \$5,101,172 | \$3,456,704 | \$6,745,641 |
| **2027-06** | 29 | \$4,702,181 | \$3,094,822 | \$6,309,540 |

---

## 6. Visual Previews

### Historical Sales Trend & Weekly Seasonal Decomposition
![Historical Sales Trend and Seasonal Decomposition](outputs/figures/01_sales_trend_seasonality.png)

### Actual vs. Predicted Sales on Test Period (Q4 2026)
![Actual vs Predicted Comparison](outputs/figures/02_actual_vs_predicted.png)

### Model Benchmark Summary (MAPE & R²)
![Model Comparison](outputs/figures/06_model_comparison.png)

### Error & Residual Diagnostics
![Residual and Error Analysis](outputs/figures/03_residual_error_analysis.png)

### Forward Sales Forecast: Next 90 Days & 6 Months (Jan–Jun 2027)
![Forward Forecast with Confidence Bands](outputs/figures/04_future_forecast.png)

### Category-Level Demand Growth & Peak Seasonality
![Category Demand Breakdown](outputs/figures/05_category_demand_breakdown.png)

---

## 7. Key Business Insights & Planning Recommendations

1. **Front-load Q4 inventory 4–6 weeks early:** Electronics and Apparel peak sharply in **November–December** (1.3×–1.56× average monthly volume). Placing supplier orders by early October mitigates holiday stockouts when demand spikes up to **\$350k/day**.
2. **Align staffing to the Fri–Sun weekly wave:** Daily sales reliably surge on Fridays, Saturdays, and Sundays across every category. Dynamic shift scheduling lowers weekday idle cost and improves weekend checkout/fulfillment throughput.
3. **Tailor safety stock by category & confidence bound:**
   - **High-margin / seasonal categories (Electronics, Beauty):** Order toward the `upper_80`–`upper_95` band ahead of peak events (Valentine's Day, Mother's Day, Black Friday).
   - **Steady staples (Groceries):** Order closer to the point forecast to minimize spoilage and maximize turnover.
4. **Refresh the model monthly with new actuals:** In stable months (`Oct 2026`), recursive Gradient Boosting achieved **1.72% MAPE**, while error grew in late Q4 holiday peaks. Retraining monthly and re-anchoring lag buffers prevents error drift across long horizons.

---

## 8. Project Structure

```text
FUTURE_ML_01/
├── data/
│   └── sales_data.csv                 # Reproducible 3-year daily retail dataset (27,400 rows)
├── notebooks/
│   └── sales_forecasting.ipynb        # Executed end-to-end analysis notebook with saved outputs
├── outputs/
│   ├── figures/                       # 6 high-resolution (300 DPI) business visuals
│   ├── future_forecast.csv            # 180-day forward forecast with 80% & 95% CIs
│   ├── model_metrics.csv              # Model evaluation summary (MAE, RMSE, MAPE, R²)
│   └── test_predictions.csv           # Day-by-day test set predictions for all 5 models
├── src/
│   ├── generate_data.py               # Reproducible dataset generator (SEED = 42)
│   └── forecast.py                    # End-to-end training, evaluation & visualization script
├── requirements.txt                   # Pinned Python dependencies
├── .gitignore
└── README.md
```

---

## 9. How to Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/sujith-67/FUTURE_ML_01.git
cd FUTURE_ML_01

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Regenerate the dataset
python src/generate_data.py

# 4. Run the full forecasting pipeline & regenerate all outputs/figures
python src/forecast.py

# 5. Launch the interactive Jupyter notebook
jupyter notebook notebooks/sales_forecasting.ipynb
```
