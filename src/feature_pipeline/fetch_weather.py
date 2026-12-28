import requests
import datetime
from src.feature_pipeline.config import (
    CITY_LAT, CITY_LON, OPENWEATHER_API_KEY
)


def fetch_current_weather():
    """Fetch current weather data for Karachi from OpenWeather."""
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {
        "lat": CITY_LAT,
        "lon": CITY_LON,
        "appid": OPENWEATHER_API_KEY,
        "units": "metric",
    }
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()

    result = {
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "source": "openweather_current",
        "temperature_c": data["main"]["temp"],
        "feels_like_c": data["main"]["feels_like"],
        "humidity_pct": data["main"]["humidity"],
        "pressure_hpa": data["main"]["pressure"],
        "wind_speed_ms": data["wind"]["speed"],
        "wind_deg": data["wind"].get("deg", None),
        "clouds_pct": data["clouds"]["all"],
        "weather_main": data["weather"][0]["main"],
        "weather_desc": data["weather"][0]["description"],
        "rain_1h_mm": data.get("rain", {}).get("1h", 0.0),
        "rain_3h_mm": data.get("rain", {}).get("3h", 0.0),
        "uvi": data.get("uvi", None),
    }
    return result


def fetch_weather_forecast():
    """Fetch 5-day / 3-hour forecast for Karachi from OpenWeather."""
    url = "https://api.openweathermap.org/data/2.5/forecast"
    params = {
        "lat": CITY_LAT,
        "lon": CITY_LON,
        "appid": OPENWEATHER_API_KEY,
        "units": "metric",
    }
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()

    forecasts = []
    for item in data["list"]:
        forecasts.append({
            "forecast_dt": item["dt_txt"],
            "temperature_c": item["main"]["temp"],
            "feels_like_c": item["main"]["feels_like"],
            "humidity_pct": item["main"]["humidity"],
            "pressure_hpa": item["main"]["pressure"],
            "wind_speed_ms": item["wind"]["speed"],
            "wind_deg": item["wind"].get("deg", None),
            "clouds_pct": item["clouds"]["all"],
            "weather_main": item["weather"][0]["main"],
            "weather_desc": item["weather"][0]["description"],
            "rain_3h_mm": item.get("rain", {}).get("3h", 0.0),
            "pop": item.get("pop", 0.0),
        })

    result = {
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "source": "openweather_forecast",
        "city": data["city"]["name"],
        "forecast_count": len(forecasts),
        "forecasts": forecasts,
    }
    return result


if __name__ == "__main__":
    print("Fetching current weather...")
    current = fetch_current_weather()
    print(f"Temperature: {current['temperature_c']}°C")
    print(f"Humidity: {current['humidity_pct']}%")
    print(f"Wind: {current['wind_speed_ms']} m/s")
    print(f"Weather: {current['weather_desc']}")
    print()

    print("Fetching forecast...")
    forecast = fetch_weather_forecast()
    print(f"Got {forecast['forecast_count']} forecast entries")
    print(f"First: {forecast['forecasts'][0]['forecast_dt']} - "
          f"{forecast['forecasts'][0]['temperature_c']}°C")