"""
Generates a synthetic daily contact-center call volume dataset.
Mimics real-world patterns: weekly seasonality, yearly trend, holiday spikes, noise.
This is clearly documented as SYNTHETIC data — no real company data is used.
"""
import numpy as np
import pandas as pd

def generate_call_volume_data(start_date="2023-01-01", days=730, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=days, freq="D")

    # Base volume + slow upward trend (business growth)
    trend = np.linspace(400, 550, days)

    # Weekly seasonality: weekdays busier than weekends
    dow = dates.dayofweek
    weekly = np.where(dow < 5, 1.0, 0.55)

    # Yearly seasonality: Nov-Dec spike (holiday support tickets), summer dip
    day_of_year = dates.dayofyear
    yearly = 1 + 0.15 * np.sin(2 * np.pi * (day_of_year - 60) / 365)
    holiday_spike = np.where((dates.month == 12) & (dates.day.isin(range(15, 26))), 1.4, 1.0)

    # Random noise + occasional outlier spikes (outage days, product launches)
    noise = rng.normal(0, 18, days)
    outlier_mask = rng.random(days) < 0.01
    outlier = np.where(outlier_mask, rng.uniform(150, 300, days), 0)

    volume = trend * weekly * yearly * holiday_spike + noise + outlier
    volume = np.clip(volume, 50, None).round().astype(int)

    df = pd.DataFrame({
        "ds": dates,          # Prophet expects 'ds'/'y' column names
        "y": volume,
        "call_volume": volume,
        "day_of_week": dates.day_name(),
        "is_weekend": (dow >= 5).astype(int),
        "is_holiday_period": holiday_spike > 1.0,
    })
    return df

if __name__ == "__main__":
    df = generate_call_volume_data()
    df.to_csv("call_volume_data.csv", index=False)
    print(f"Generated {len(df)} days of synthetic call volume data")
    print(df.head())
    print(f"\nSaved to call_volume_data.csv")
