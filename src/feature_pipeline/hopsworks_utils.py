import os
import hopsworks
import pandas as pd
from src.feature_pipeline.config import HOPSWORKS_API_KEY, HOPSWORKS_PROJECT_NAME


PROCESSED_DATA_DIR = os.path.join("data", "processed")


def get_feature_store():
    """Connect to Hopsworks and return the feature store handle."""
    project = hopsworks.login(
        api_key_value=HOPSWORKS_API_KEY,
        project=HOPSWORKS_PROJECT_NAME,
    )
    fs = project.get_feature_store()
    return fs


def get_model_registry():
    """Connect to Hopsworks and return the model registry handle."""
    project = hopsworks.login(
        api_key_value=HOPSWORKS_API_KEY,
        project=HOPSWORKS_PROJECT_NAME,
    )
    mr = project.get_model_registry()
    return mr


def save_features_locally(df, filename="features_latest.parquet"):
    """Save features as parquet file for training pipeline."""
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    filepath = os.path.join(PROCESSED_DATA_DIR, filename)
    df.to_parquet(filepath, index=False)
    print(f"Saved {len(df)} rows to {filepath}")
    return filepath


def load_features_locally(filename="features_latest.parquet"):
    """Load features from local parquet file."""
    filepath = os.path.join(PROCESSED_DATA_DIR, filename)
    df = pd.read_parquet(filepath)
    print(f"Loaded {len(df)} rows from {filepath}")
    return df


def upload_weather_features(df):
    """Save features locally and attempt Hopsworks upload."""
    save_features_locally(df)

    try:
        fs = get_feature_store()
        fg = fs.get_or_create_feature_group(
            name="karachi_weather_features",
            version=1,
            description="Hourly weather and AQI features for Karachi",
            primary_key=["timestamp"],
            event_time="timestamp",
            online_enabled=True,
        )
        fg.insert(df, write_options={"start_offline_materialization": False})
        print(f"Uploaded {len(df)} rows to Hopsworks feature group")
    except Exception as e:
        print(f"Hopsworks upload skipped (free tier limitation): {e}")
        print("Features saved locally in data/processed/ for training.")

    return df


if __name__ == "__main__":
    print("Testing Hopsworks connection...")
    fs = get_feature_store()
    print(f"Connected to feature store: {fs.name}")
    mr = get_model_registry()
    print("Model registry connected!")
    print("Connection successful!")