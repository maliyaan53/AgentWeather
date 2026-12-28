import requests
import datetime
from src.feature_pipeline.config import CITY_NAME, AQICN_API_KEY


def fetch_aqi_data():
    """Fetch current AQI data for Karachi from AQICN."""
    url = f"https://api.waqi.info/feed/{CITY_NAME}/"
    params = {
        "token": AQICN_API_KEY,
    }
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()

    if data["status"] != "ok":
        raise ValueError(f"AQICN API error: {data.get('data', 'unknown error')}")

    aqi_data = data["data"]
    iaqi = aqi_data.get("iaqi", {})

    result = {
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "source": "aqicn",
        "aqi": aqi_data["aqi"],
        "dominant_pollutant": aqi_data.get("dominentpol", None),
        "pm25": iaqi.get("pm25", {}).get("v", None),
        "pm10": iaqi.get("pm10", {}).get("v", None),
        "o3": iaqi.get("o3", {}).get("v", None),
        "no2": iaqi.get("no2", {}).get("v", None),
        "so2": iaqi.get("so2", {}).get("v", None),
        "co": iaqi.get("co", {}).get("v", None),
        "temperature_c": iaqi.get("t", {}).get("v", None),
        "humidity_pct": iaqi.get("h", {}).get("v", None),
        "pressure_hpa": iaqi.get("p", {}).get("v", None),
        "wind_speed_ms": iaqi.get("w", {}).get("v", None),
        "station_name": aqi_data.get("city", {}).get("name", None),
        "station_url": aqi_data.get("city", {}).get("url", None),
    }
    return result


if __name__ == "__main__":
    print("Fetching AQI data for Karachi...")
    aqi = fetch_aqi_data()
    print(f"AQI: {aqi['aqi']}")
    print(f"Dominant pollutant: {aqi['dominant_pollutant']}")
    print(f"PM2.5: {aqi['pm25']}")
    print(f"PM10: {aqi['pm10']}")
    print(f"Station: {aqi['station_name']}")