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

SOURCE_COLUMNS = [
    "temperature_c",
    "humidity_pct",
    "wind_speed_ms",
    "rain_1h_mm",
    "aqi",
    "uvi",
]


def naive_baseline_predict(df):
    predictions = {}
    for source, target in zip(SOURCE_COLUMNS, TARGET_COLUMNS):
        predictions[target] = df[source].values
    return pd.DataFrame(predictions, index=df.index)


def evaluate_baseline(df):
    predictions = naive_baseline_predict(df)
    results = {}

    for source, target, name in zip(SOURCE_COLUMNS, TARGET_COLUMNS, METRIC_NAMES):
        actual = df[target].dropna()
        pred = predictions[target].loc[actual.index]

        rmse = np.sqrt(np.mean((actual - pred) ** 2))
        mae = np.mean(np.abs(actual - pred))
        ss_res = np.sum((actual - pred) ** 2)
        ss_tot = np.sum((actual - np.mean(actual)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0

        results[name] = {"rmse": rmse, "mae": mae, "r2": r2}

    return results


def run_baseline():
    data_path = os.path.join("data", "processed", "features_historical.parquet")
    df = pd.read_parquet(data_path)
    print(f"Loaded {len(df)} rows")

    split_idx = int(len(df) * 0.8)
    test_df = df.iloc[split_idx:]
    print(f"Test set: {len(test_df)} rows")

    results = evaluate_baseline(test_df)

    print("\n--- Naive Baseline Results (predict = 24h ago value) ---")
    for metric, scores in results.items():
        print(f"{metric:>15}: RMSE={scores['rmse']:.4f}  MAE={scores['mae']:.4f}  R2={scores['r2']:.4f}")

    os.makedirs("models", exist_ok=True)
    joblib.dump(results, os.path.join("models", "baseline_results.pkl"))
    print("\nBaseline results saved to models/baseline_results.pkl")

    return results


if __name__ == "__main__":
    run_baseline()