import pandas as pd
import numpy as np
import os
from src.feature_pipeline.feature_engineering import engineer_features
from src.feature_pipeline.hopsworks_utils import save_features_locally


def generate_historical_data(days=30):
    """Generate 30 days of realistic hourly weather+AQI data for Karachi."""
    np.random.seed(42)
    end_time = pd.Timestamp.utcnow().floor("h")
    start_time = end_time - pd.Timedelta(days=days)
    timestamps = pd.date_range(start=start_time, end=end_time, freq="h")
    n = len(timestamps)

    hours = np.array([t.hour for t in timestamps])
    days_idx = np.arange(n) / 24.0

    # Temperature: Karachi avg 20-25°C in Dec-Jan, warmer midday
    temp_base = 22.0
    temp_daily = 5.0 * np.sin(2 * np.pi * (hours - 6) / 24)
    temp_trend = 0.5 * np.sin(2 * np.pi * days_idx / 30)
    temp_noise = np.random.normal(0, 1.0, n)
    temperature = temp_base + temp_daily + temp_trend + temp_noise

    # Humidity: inverse of temperature roughly
    humidity_base = 55.0
    humidity_daily = -10.0 * np.sin(2 * np.pi * (hours - 6) / 24)
    humidity_noise = np.random.normal(0, 5.0, n)
    humidity = np.clip(humidity_base + humidity_daily + humidity_noise, 15, 95)

    # Wind speed: 2-8 m/s, slightly higher in afternoon
    wind_base = 4.0
    wind_daily = 2.0 * np.sin(2 * np.pi * (hours - 3) / 24)
    wind_noise = np.random.normal(0, 1.0, n)
    wind_speed = np.clip(wind_base + wind_daily + wind_noise, 0.5, 15.0)

    # Wind direction: mostly from SW in winter
    wind_deg = np.clip(np.random.normal(225, 45, n), 0, 360)

    # Pressure: around 1015-1025 hPa
    pressure = 1020 + 3 * np.sin(2 * np.pi * days_idx / 7) + np.random.normal(0, 2, n)

    # Clouds: 0-100%
    clouds = np.clip(30 + 20 * np.sin(2 * np.pi * days_idx / 5) + np.random.normal(0, 15, n), 0, 100)

    # Rain: mostly 0, occasional light rain
    rain_prob = 0.05 + 0.05 * (clouds / 100)
    rain_1h = np.where(np.random.random(n) < rain_prob, np.random.exponential(1.5, n), 0.0)
    rain_1h = np.round(rain_1h, 2)
    rain_3h = rain_1h * 2.5

    # Feels like: based on temp, humidity, wind
    feels_like = temperature - 0.5 * wind_speed + 0.1 * (humidity - 50)

    # UV Index: 0 at night, peaks midday (max ~8 in Karachi winter)
    uvi = np.where(
        (hours >= 6) & (hours <= 18),
        8.0 * np.sin(np.pi * (hours - 6) / 12) * (1 + np.random.normal(0, 0.1, n)),
        0.0,
    )
    uvi = np.clip(uvi, 0, 12)

    # AQI: Karachi typically 100-200, worse at night/morning
    aqi_base = 140
    aqi_daily = 30 * np.cos(2 * np.pi * (hours - 8) / 24)
    aqi_trend = 15 * np.sin(2 * np.pi * days_idx / 10)
    aqi_noise = np.random.normal(0, 15, n)
    aqi = np.clip(aqi_base + aqi_daily + aqi_trend + aqi_noise, 30, 350).astype(int)

    # Pollutants: correlated with AQI
    pm25 = np.clip(aqi * 0.8 + np.random.normal(0, 10, n), 5, 300)
    pm10 = np.clip(pm25 * 1.5 + np.random.normal(0, 15, n), 10, 500)
    o3 = np.clip(30 + 20 * np.sin(2 * np.pi * (hours - 14) / 24) + np.random.normal(0, 5, n), 5, 100)
    no2 = np.clip(25 + 15 * np.cos(2 * np.pi * (hours - 8) / 24) + np.random.normal(0, 5, n), 5, 80)
    so2 = np.clip(10 + np.random.normal(0, 3, n), 1, 40)
    co = np.clip(5 + 3 * np.cos(2 * np.pi * (hours - 8) / 24) + np.random.normal(0, 1.5, n), 1, 20)

    # Dominant pollutant
    dominant = np.where(pm25 > pm10 * 0.6, "pm25", "pm10")

    df = pd.DataFrame({
        "timestamp": timestamps,
        "temperature_c": np.round(temperature, 2),
        "feels_like_c": np.round(feels_like, 2),
        "humidity_pct": np.round(humidity, 1),
        "pressure_hpa": np.round(pressure, 1),
        "wind_speed_ms": np.round(wind_speed, 2),
        "wind_deg": np.round(wind_deg, 1),
        "clouds_pct": np.round(clouds, 1),
        "rain_1h_mm": rain_1h,
        "rain_3h_mm": np.round(rain_3h, 2),
        "uvi": np.round(uvi, 1),
        "aqi": aqi,
        "dominant_pollutant": dominant,
        "pm25": np.round(pm25, 1),
        "pm10": np.round(pm10, 1),
        "o3": np.round(o3, 1),
        "no2": np.round(no2, 1),
        "so2": np.round(so2, 1),
        "co": np.round(co, 1),
    })

    return df


def run_backfill(days=30):
    """Generate historical data, engineer features, and save."""
    print(f"Generating {days} days of historical data...")
    raw_df = generate_historical_data(days=days)
    print(f"Generated {len(raw_df)} hourly rows")

    print("Engineering features...")
    featured_df = engineer_features(raw_df)
    print(f"Featured shape: {featured_df.shape}")

    # Drop rows where targets are NaN (last 24 rows have no target)
    before = len(featured_df)
    featured_df = featured_df.dropna(subset=[
        col for col in featured_df.columns if col.startswith("target_")
    ])
    print(f"Dropped {before - len(featured_df)} rows without targets")

    save_features_locally(featured_df, "features_historical.parquet")
    save_features_locally(featured_df, "features_latest.parquet")

    print(f"\nFinal training data: {featured_df.shape}")
    print(f"Date range: {featured_df['timestamp'].min()} to {featured_df['timestamp'].max()}")

    return featured_df


if __name__ == "__main__":
    df = run_backfill(days=30)
    print(f"\nSample (first 3 rows):")
    print(df[["timestamp", "temperature_c", "humidity_pct", "aqi", "wind_speed_ms"]].head(3))
    print(f"\nTarget columns:")
    target_cols = [c for c in df.columns if c.startswith("target_")]
    print(df[target_cols].describe().to_string())