import json
import os
import datetime
from src.feature_pipeline.fetch_weather import (
    fetch_current_weather,
    fetch_weather_forecast,
)
from src.feature_pipeline.fetch_aqi import fetch_aqi_data


RAW_DATA_DIR = os.path.join("data", "raw")


def save_json(data, filename):
    """Save a dictionary as a JSON file in data/raw/."""
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    filepath = os.path.join(RAW_DATA_DIR, filename)
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved: {filepath}")
    return filepath


def fetch_and_save_all():
    """Fetch weather + AQI data and save as timestamped JSON files."""
    now = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")

    print("=" * 50)
    print(f"Fetching all data at {now}")
    print("=" * 50)

    # Fetch current weather
    print("\n1. Fetching current weather...")
    try:
        current_weather = fetch_current_weather()
        save_json(current_weather, f"weather_current_{now}.json")
        print(f"   Temperature: {current_weather['temperature_c']}°C")
    except Exception as e:
        print(f"   ERROR fetching current weather: {e}")
        current_weather = None

    # Fetch weather forecast
    print("\n2. Fetching weather forecast...")
    try:
        forecast = fetch_weather_forecast()
        save_json(forecast, f"weather_forecast_{now}.json")
        print(f"   Got {forecast['forecast_count']} forecast entries")
    except Exception as e:
        print(f"   ERROR fetching forecast: {e}")
        forecast = None

    # Fetch AQI
    print("\n3. Fetching AQI data...")
    try:
        aqi = fetch_aqi_data()
        save_json(aqi, f"aqi_{now}.json")
        print(f"   AQI: {aqi['aqi']}")
    except Exception as e:
        print(f"   ERROR fetching AQI: {e}")
        aqi = None

    print("\n" + "=" * 50)
    success_count = sum(1 for x in [current_weather, forecast, aqi] if x is not None)
    print(f"Done. {success_count}/3 fetches successful.")
    print("=" * 50)

    return {
        "current_weather": current_weather,
        "forecast": forecast,
        "aqi": aqi,
    }


if __name__ == "__main__":
    fetch_and_save_all()