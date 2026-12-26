import os
from dotenv import load_dotenv

load_dotenv()

CITY_NAME = "Karachi"
CITY_LAT = 24.8607
CITY_LON = 67.0011

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
AQICN_API_KEY = os.getenv("AQICN_API_KEY")
HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

HOPSWORKS_PROJECT_NAME = "AgentWeatherKarachi"