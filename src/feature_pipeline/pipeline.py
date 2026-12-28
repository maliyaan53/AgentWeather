from src.feature_pipeline.fetch_weather import (
    fetch_current_weather,
    fetch_weather_forecast,
)
from src.feature_pipeline.fetch_aqi import fetch_aqi_data
from src.feature_pipeline.process_data import (
    process_current_weather,
    process_aqi,
    fuse_weather_aqi,
    impute_missing,
)
from src.feature_pipeline.feature_engineering import engineer_features
from src.feature_pipeline.hopsworks_utils import upload_weather_features


def run_pipeline(upload=True):
    """Run the full feature pipeline: fetch -> process -> engineer -> upload."""
    print("=" * 50)
    print("FEATURE PIPELINE START")
    print("=" * 50)

    # Step 1: Fetch raw data
    print("\n[1/4] Fetching raw data...")
    try:
        raw_weather = fetch_current_weather()
        print(f"  Weather: {raw_weather['temperature_c']}°C")
    except Exception as e:
        print(f"  ERROR fetching weather: {e}")
        return None

    try:
        raw_aqi = fetch_aqi_data()
        print(f"  AQI: {raw_aqi['aqi']}")
    except Exception as e:
        print(f"  ERROR fetching AQI: {e}")
        return None

    # Step 2: Process and fuse
    print("\n[2/4] Processing and fusing data...")
    weather_df = process_current_weather(raw_weather)
    aqi_df = process_aqi(raw_aqi)
    fused_df = fuse_weather_aqi(weather_df, aqi_df)
    fused_df = impute_missing(fused_df)
    print(f"  Fused shape: {fused_df.shape}")

    # Step 3: Feature engineering
    print("\n[3/4] Engineering features...")
    featured_df = engineer_features(fused_df)
    print(f"  Featured shape: {featured_df.shape}")
    print(f"  Columns: {len(featured_df.columns)}")

    # Step 4: Upload to Hopsworks
    if upload:
        print("\n[4/4] Uploading to Hopsworks...")
        try:
            upload_weather_features(featured_df)
            print("  Upload successful!")
        except Exception as e:
            print(f"  ERROR uploading: {e}")
    else:
        print("\n[4/4] Skipping upload (upload=False)")

    print("\n" + "=" * 50)
    print("FEATURE PIPELINE COMPLETE")
    print("=" * 50)

    return featured_df


if __name__ == "__main__":
    df = run_pipeline(upload=True)
    if df is not None:
        print(f"\nFinal DataFrame:")
        print(df.head().to_string())