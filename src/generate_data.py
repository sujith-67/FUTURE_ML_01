"""Generate a realistic, reproducible 3-year daily retail sales dataset.

Produces data/sales_data.csv covering 2024-01-01 through 2026-12-31 across
5 stores and 5 product categories (27,400 rows) with:
- Steady upward business growth trend
- Category-specific annual seasonality
- Day-of-week demand patterns (weekend lift)
- Holiday and retail event spikes (New Year, Valentine's, Back-to-School,
  Black Friday / Cyber Monday, Christmas)
- Promotional discount bursts and realistic footfall / noise
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
START_DATE = "2024-01-01"
END_DATE = "2026-12-31"

STORES = [
    {"store_id": "STR_01", "region": "North", "size_factor": 1.25},
    {"store_id": "STR_02", "region": "South", "size_factor": 1.05},
    {"store_id": "STR_03", "region": "East", "size_factor": 1.15},
    {"store_id": "STR_04", "region": "West", "size_factor": 1.35},
    {"store_id": "STR_05", "region": "Central", "size_factor": 0.85},
]

CATEGORIES = [
    {
        "category": "Electronics",
        "base_units": 26,
        "unit_price": 240.0,
        "price_std": 12.0,
        "growth_rate": 0.14,
        "dow_weights": [0.85, 0.84, 0.88, 0.94, 1.12, 1.28, 1.18],
        "month_weights": [0.86, 0.84, 0.90, 0.92, 0.95, 0.98, 0.96, 1.02, 1.00, 1.08, 1.48, 1.56],
        "holiday_boost": 0.72,
    },
    {
        "category": "Apparel",
        "base_units": 58,
        "unit_price": 48.0,
        "price_std": 3.5,
        "growth_rate": 0.08,
        "dow_weights": [0.80, 0.82, 0.86, 0.94, 1.15, 1.35, 1.24],
        "month_weights": [0.78, 0.88, 1.04, 1.10, 1.08, 0.96, 0.92, 1.12, 1.06, 1.04, 1.28, 1.34],
        "holiday_boost": 0.50,
    },
    {
        "category": "Home & Kitchen",
        "base_units": 36,
        "unit_price": 75.0,
        "price_std": 5.0,
        "growth_rate": 0.10,
        "dow_weights": [0.86, 0.86, 0.90, 0.95, 1.08, 1.28, 1.22],
        "month_weights": [0.84, 0.86, 0.98, 1.06, 1.12, 1.10, 1.04, 1.00, 0.96, 1.02, 1.22, 1.28],
        "holiday_boost": 0.42,
    },
    {
        "category": "Groceries",
        "base_units": 145,
        "unit_price": 14.5,
        "price_std": 0.8,
        "growth_rate": 0.06,
        "dow_weights": [0.92, 0.90, 0.92, 0.96, 1.10, 1.22, 1.16],
        "month_weights": [0.96, 0.95, 0.98, 1.00, 1.01, 1.00, 1.02, 1.00, 0.98, 1.00, 1.08, 1.12],
        "holiday_boost": 0.28,
    },
    {
        "category": "Beauty & Personal Care",
        "base_units": 52,
        "unit_price": 32.0,
        "price_std": 2.2,
        "growth_rate": 0.11,
        "dow_weights": [0.84, 0.85, 0.89, 0.95, 1.14, 1.30, 1.20],
        "month_weights": [0.88, 1.08, 0.96, 0.98, 1.14, 1.00, 0.96, 1.00, 0.98, 1.02, 1.22, 1.32],
        "holiday_boost": 0.48,
    },
]


def get_holiday_dates(years: list[int]) -> set[pd.Timestamp]:
    """Return key retail holidays / peak shopping dates for the given years."""
    holidays: set[pd.Timestamp] = set()
    for y in years:
        fixed = [
            f"{y}-01-01",  # New Year's Day
            f"{y}-02-14",  # Valentine's Day
            f"{y}-05-12",  # Mother's Day retail window
            f"{y}-07-04",  # Mid-year holiday
            f"{y}-08-15",  # Back-to-School peak
            f"{y}-10-31",  # Halloween / Autumn event
            f"{y}-12-23",  # Last-minute holiday shopping
            f"{y}-12-24",  # Christmas Eve
            f"{y}-12-25",  # Christmas Day (post-peak gift cards / online)
            f"{y}-12-26",  # Boxing Day / post-holiday sale
            f"{y}-12-31",  # New Year's Eve
        ]
        for d in fixed:
            holidays.add(pd.Timestamp(d))

        # US Thanksgiving (4th Thursday of November) + Black Friday + Cyber Monday
        nov = pd.date_range(f"{y}-11-01", f"{y}-11-30", freq="D")
        thursdays = nov[nov.dayofweek == 3]
        thanksgiving = thursdays[3]
        holidays.add(thanksgiving)
        holidays.add(thanksgiving + pd.Timedelta(days=1))  # Black Friday
        holidays.add(thanksgiving + pd.Timedelta(days=2))  # Small Business Saturday
        holidays.add(thanksgiving + pd.Timedelta(days=4))  # Cyber Monday

    return holidays


def get_holiday_intensity(date: pd.Timestamp, holidays: set[pd.Timestamp]) -> float:
    """Return a multiplier boost for peak shopping events."""
    if date not in holidays:
        return 0.0
    if date.month == 11 and date.day >= 22:
        # Black Friday / Cyber Monday weekend
        return 1.35 if date.dayofweek == 4 else 0.95
    if date.month == 12 and date.day in (23, 24, 26):
        return 1.05
    if date.month == 12 and date.day == 25:
        return 0.45
    return 0.60


def generate_dataset(output_path: Path | None = None) -> pd.DataFrame:
    """Generate the full daily retail sales DataFrame and optionally save to CSV."""
    rng = np.random.default_rng(SEED)
    dates = pd.date_range(START_DATE, END_DATE, freq="D")
    n_days = len(dates)
    years = sorted(dates.year.unique().tolist())
    holidays = get_holiday_dates(years)

    # Smooth macro seasonality factor per day (used lightly for footfall coherence)
    t = np.arange(n_days) / 365.25
    macro_wave = 1.0 + 0.04 * np.sin(2 * np.pi * (np.arange(n_days) - 30) / 365.25)

    # Precompute date-level flags
    date_holiday_flag = np.array([1 if d in holidays else 0 for d in dates], dtype=int)
    date_holiday_intensity = np.array([get_holiday_intensity(d, holidays) for d in dates])

    # Precompute promotional windows (roughly 12% of days per store/category, clustered)
    rows: list[dict] = []

    for store in STORES:
        store_id = store["store_id"]
        region = store["region"]
        size_factor = store["size_factor"]

        for cat in CATEGORIES:
            cat_name = cat["category"]
            base_units = cat["base_units"]
            base_price = cat["unit_price"]
            price_std = cat["price_std"]
            growth_rate = cat["growth_rate"]
            dow_w = np.array(cat["dow_weights"])
            month_w = np.array(cat["month_weights"])
            hol_boost = cat["holiday_boost"]

            # Compound growth trend over the 3-year window
            trend = (1.0 + growth_rate) ** t

            # Calendar multipliers
            dow_mult = dow_w[dates.dayofweek.to_numpy()]
            month_mult = month_w[dates.month.to_numpy() - 1]
            hol_mult = 1.0 + hol_boost * date_holiday_intensity

            # Generate realistic promotional calendar (~11% of days)
            is_promo = np.zeros(n_days, dtype=int)
            i = 0
            while i < n_days:
                if date_holiday_flag[i] == 1 and rng.random() < 0.65:
                    dur = int(rng.integers(2, 5))
                    is_promo[i : min(i + dur, n_days)] = 1
                    i += dur + 3
                elif rng.random() < 0.025:
                    dur = int(rng.integers(2, 6))
                    is_promo[i : min(i + dur, n_days)] = 1
                    i += dur + 10
                else:
                    i += 1

            # Discount percentages (0% on non-promo days, 5–25% on promo days)
            discount_pct = np.where(
                is_promo == 1,
                np.round(rng.uniform(0.05, 0.25, size=n_days), 2),
                0.0,
            )
            # Promotion elasticity lifts unit volume
            promo_mult = 1.0 + discount_pct * 1.45

            # Autocorrelated slight noise + idiosyncratic daily noise
            raw_noise = rng.normal(0.0, 0.08, size=n_days)
            ar_noise = np.zeros(n_days)
            for idx in range(1, n_days):
                ar_noise[idx] = 0.25 * ar_noise[idx - 1] + raw_noise[idx]
            noise_mult = np.clip(1.0 + ar_noise, 0.72, 1.35)

            expected_units = (
                base_units
                * size_factor
                * trend
                * dow_mult
                * month_mult
                * hol_mult
                * promo_mult
                * macro_wave
                * noise_mult
            )
            units_sold = np.maximum(1, np.round(expected_units)).astype(int)

            # Slight unit price variation + mild annual inflation (~2%/yr)
            inflation = (1.02) ** t
            unit_price = np.round(
                np.maximum(base_price * 0.65, base_price * inflation + rng.normal(0, price_std * 0.25, n_days)),
                2,
            )

            # Net realized revenue after discount
            sales_revenue = np.round(units_sold * unit_price * (1.0 - discount_pct), 2)

            # Realistic store-category footfall estimate
            footfall = np.maximum(
                units_sold,
                np.round(units_sold * rng.uniform(2.6, 4.4, size=n_days)),
            ).astype(int)

            for idx in range(n_days):
                rows.append(
                    {
                        "date": dates[idx].strftime("%Y-%m-%d"),
                        "store_id": store_id,
                        "region": region,
                        "category": cat_name,
                        "units_sold": int(units_sold[idx]),
                        "unit_price": float(unit_price[idx]),
                        "discount_pct": float(discount_pct[idx]),
                        "is_promotion": int(is_promo[idx]),
                        "is_holiday": int(date_holiday_flag[idx]),
                        "sales_revenue": float(sales_revenue[idx]),
                        "footfall": int(footfall[idx]),
                    }
                )

    df = pd.DataFrame(rows).sort_values(["date", "store_id", "category"]).reset_index(drop=True)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"Saved {len(df):,} rows to {output_path}")

    return df


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    out_file = project_root / "data" / "sales_data.csv"
    df_out = generate_dataset(out_file)
    print(f"Date range: {df_out['date'].min()} to {df_out['date'].max()}")
    print(f"Stores: {df_out['store_id'].nunique()} | Categories: {df_out['category'].nunique()}")
    print(f"Total revenue: ${df_out['sales_revenue'].sum():,.2f}")
