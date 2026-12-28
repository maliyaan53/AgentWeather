import pandas as pd
import numpy as np
import datetime


def process_current_weather(raw_weather):
    """Convert raw weather dict to a single-row DataFrame."""
    row = {
        "timestamp": pd.Timestamp.utcnow().floor("h"),
        "temperature_c": raw_weather["temperature_c"],
        "feels_like_c": raw_weather["feels_like_c"],
        "humidity_pct": raw_weather["humidity_pct"],
        "pressure_hpa": raw_weather["pressure_hpa"],
        "wind_speed_ms": raw_weather["wind_speed_ms"],
        "wind_deg": raw_weather.get("wind_deg", np.nan),
        "clouds_pct": raw_weather["clouds_pct"],
        "rain_1h_mm": raw_weather.get("rain_1h_mm", 0.0),
        "rain_3h_mm": raw_weather.get("rain_3h_mm", 0.0),
        "uvi": raw_weather.get("uvi", np.nan),
    }
    df = pd.DataFrame([row])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def process_forecast(raw_forecast):
    """Convert raw forecast dict to a DataFrame with multiple rows."""
    rows = []
    for entry in raw_forecast["forecasts"]:
        rows.append({
            "timestamp": pd.to_datetime(entry["forecast_dt"]),
            "temperature_c": entry["temperature_c"],
            "feels_like_c": entry["feels_like_c"],
            "humidity_pct": entry["humidity_pct"],
            "pressure_hpa": entry["pressure_hpa"],
            "wind_speed_ms": entry["wind_speed_ms"],
            "wind_deg": entry.get("wind_deg", np.nan),
            "clouds_pct": entry["clouds_pct"],
            "rain_3h_mm": entry.get("rain_3h_mm", 0.0),
            "pop": entry.get("pop", 0.0),
        })
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def process_aqi(raw_aqi):
    """Convert raw AQI dict to a single-row DataFrame."""
    row = {
        "timestamp": pd.Timestamp.utcnow().floor("h"),
        "aqi": raw_aqi["aqi"],
        "dominant_pollutant": raw_aqi.get("dominant_pollutant", None),
        "pm25": raw_aqi.get("pm25", np.nan),
        "pm10": raw_aqi.get("pm10", np.nan),
        "o3": raw_aqi.get("o3", np.nan),
        "no2": raw_aqi.get("no2", np.nan),
        "so2": raw_aqi.get("so2", np.nan),
        "co": raw_aqi.get("co", np.nan),
    }
    df = pd.DataFrame([row])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def fuse_weather_aqi(weather_df, aqi_df):
    """Merge weather and AQI data on timestamp."""
    merged = pd.merge(weather_df, aqi_df, on="timestamp", how="outer")
    merged = merged.sort_values("timestamp").reset_index(drop=True)
    return merged


def impute_missing(df):
    """Fill missing values with sensible defaults."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    if "dominant_pollutant" in df.columns:
        df["dominant_pollutant"] = df["dominant_pollutant"].fillna("unknown")

    return df


if __name__ == "__main__":
    from src.feature_pipeline.fetch_weather import fetch_current_weather
    from src.feature_pipeline.fetch_aqi import fetch_aqi_data

    print("Fetching and processing data...")
    raw_weather = fetch_current_weather()
    raw_aqi = fetch_aqi_data()

    weather_df = process_current_weather(raw_weather)
    aqi_df = process_aqi(raw_aqi)

    print(f"\nWeather columns: {list(weather_df.columns)}")
    print(f"AQI columns: {list(aqi_df.columns)}")

    fused = fuse_weather_aqi(weather_df, aqi_df)
    fused = impute_missing(fused)

    print(f"\nFused shape: {fused.shape}")
    print(f"Fused columns: {list(fused.columns)}")
    print(f"\n{fused.to_string()}")