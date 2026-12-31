import pandas as pd
import numpy as np
import joblib
import os


TARGET_COLUMNS = [
    "target_temperature_c_24h",
    "target_humidity_pct_24h",
    "target_wind_speed_ms_24h",
    "target_rain_1h_mm_24h",
    "target_aqi_24h",
    "target_uvi_24h",
]

METRIC_NAMES = [
    "temperature",
    "humidity",
    "wind_speed",
    "rain",
    "aqi",
    "uvi",
]

FEATURE_EXCLUDE = ["timestamp", "dominant_pollutant"] + TARGET_COLUMNS


def load_rf_models():
    models = {}
    scaler = joblib.load(os.path.join("models", "rf_scaler.pkl"))
    feature_cols = joblib.load(os.path.join("models", "rf_feature_cols.pkl"))

    for name in METRIC_NAMES:
        model_path = os.path.join("models", f"rf_{name}.pkl")
        if os.path.exists(model_path):
            models[name] = joblib.load(model_path)

    return models, scaler, feature_cols


def generate_forecast(df=None):
    if df is None:
        data_path = os.path.join("data", "processed", "features_latest.parquet")
        if not os.path.exists(data_path):
            data_path = os.path.join("data", "processed", "features_historical.parquet")
        df = pd.read_parquet(data_path)

    latest = df.iloc[[-1]]

    models, scaler, feature_cols = load_rf_models()

    X = latest[feature_cols].fillna(latest[feature_cols].median())
    X_scaled = pd.DataFrame(
        scaler.transform(X),
        columns=feature_cols,
        index=X.index,
    )

    forecast = {}
    for name in METRIC_NAMES:
        if name in models:
            pred = models[name].predict(X_scaled)[0]
            forecast[name] = round(float(pred), 2)
        else:
            forecast[name] = None

    forecast["timestamp"] = str(latest["timestamp"].values[0]) if "timestamp" in latest.columns else "unknown"

    return forecast


def forecast_agent_node(state):
    forecast = generate_forecast()

    state["forecast"] = forecast
    state["messages"].append({
        "role": "forecast_agent",
        "content": f"24h forecast generated: temp={forecast['temperature']}C, "
                   f"humidity={forecast['humidity']}%, wind={forecast['wind_speed']}m/s, "
                   f"rain={forecast['rain']}mm, AQI={forecast['aqi']}, UVI={forecast['uvi']}",
    })

    return state


if __name__ == "__main__":
    forecast = generate_forecast()
    print("24-Hour Forecast for Karachi:")
    print(f"  Temperature: {forecast['temperature']} C")
    print(f"  Humidity:    {forecast['humidity']} %")
    print(f"  Wind Speed:  {forecast['wind_speed']} m/s")
    print(f"  Rain:        {forecast['rain']} mm")
    print(f"  AQI:         {forecast['aqi']}")
    print(f"  UV Index:    {forecast['uvi']}")