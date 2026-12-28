import pandas as pd
import numpy as np


def add_time_features(df):
    """Add hour, day of week, month, and cyclical time features."""
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["month"] = df["timestamp"].dt.month

    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    return df


def add_lag_features(df, columns, lags):
    """Add lagged versions of specified columns."""
    df = df.sort_values("timestamp").reset_index(drop=True)
    for col in columns:
        for lag in lags:
            df[f"{col}_lag_{lag}h"] = df[col].shift(lag)
    return df


def add_rolling_features(df, columns, windows):
    """Add rolling mean and std for specified columns."""
    df = df.sort_values("timestamp").reset_index(drop=True)
    for col in columns:
        for window in windows:
            df[f"{col}_rolling_mean_{window}h"] = (
                df[col].rolling(window=window, min_periods=1).mean()
            )
            df[f"{col}_rolling_std_{window}h"] = (
                df[col].rolling(window=window, min_periods=1).std()
            )
    return df


def add_target_columns(df):
    """Add 24-hour-ahead target columns for the 6 forecast metrics."""
    target_cols = [
        "temperature_c",
        "humidity_pct",
        "wind_speed_ms",
        "rain_1h_mm",
        "aqi",
        "uvi",
    ]
    for col in target_cols:
        if col in df.columns:
            df[f"target_{col}_24h"] = df[col].shift(-24)
    return df


def engineer_features(df):
    """Run all feature engineering steps."""
    df = add_time_features(df)

    lag_columns = ["temperature_c", "humidity_pct", "wind_speed_ms", "aqi"]
    lag_columns = [c for c in lag_columns if c in df.columns]
    df = add_lag_features(df, lag_columns, lags=[1, 3, 6, 12, 24])

    rolling_columns = ["temperature_c", "humidity_pct", "aqi"]
    rolling_columns = [c for c in rolling_columns if c in df.columns]
    df = add_rolling_features(df, rolling_columns, windows=[3, 6, 12, 24])

    df = add_target_columns(df)

    return df


if __name__ == "__main__":
    from src.feature_pipeline.fetch_weather import fetch_current_weather
    from src.feature_pipeline.fetch_aqi import fetch_aqi_data
    from src.feature_pipeline.process_data import (
        process_current_weather, process_aqi,
        fuse_weather_aqi, impute_missing,
    )

    print("Fetching data...")
    raw_weather = fetch_current_weather()
    raw_aqi = fetch_aqi_data()

    weather_df = process_current_weather(raw_weather)
    aqi_df = process_aqi(raw_aqi)
    fused = fuse_weather_aqi(weather_df, aqi_df)
    fused = impute_missing(fused)

    print(f"Before engineering: {fused.shape}")
    engineered = engineer_features(fused)
    print(f"After engineering: {engineered.shape}")
    print(f"\nAll columns ({len(engineered.columns)}):")
    for col in engineered.columns:
        print(f"  {col}")