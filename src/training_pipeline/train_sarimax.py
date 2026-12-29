import pandas as pd
import numpy as np
import joblib
import os
import warnings
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")


TARGET_COLUMNS = [
    "target_temperature_c_24h",
    "target_humidity_pct_24h",
    "target_wind_speed_ms_24h",
    "target_rain_1h_mm_24h",
    "target_aqi_24h",
    "target_uvi_24h",
]

SOURCE_COLUMNS = [
    "temperature_c",
    "humidity_pct",
    "wind_speed_ms",
    "rain_1h_mm",
    "aqi",
    "uvi",
]

METRIC_NAMES = [
    "temperature",
    "humidity",
    "wind_speed",
    "rain",
    "aqi",
    "uvi",
]


def train_sarimax():
    data_path = os.path.join("data", "processed", "features_historical.parquet")
    df = pd.read_parquet(data_path)
    print(f"Loaded {len(df)} rows")

    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    print(f"Train: {len(train_df)} rows, Test: {len(test_df)} rows")

    os.makedirs("models", exist_ok=True)
    results = {}

    print("\n--- SARIMAX Results ---")
    for source, target, name in zip(SOURCE_COLUMNS, TARGET_COLUMNS, METRIC_NAMES):
        print(f"Training {name}...", end=" ", flush=True)

        y_train = train_df[source].fillna(method="ffill").fillna(0).values
        y_test_actual = test_df[target].fillna(test_df[target].median()).values

        try:
            model = SARIMAX(
                y_train,
                order=(1, 1, 1),
                seasonal_order=(1, 0, 1, 24),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            fitted = model.fit(disp=False, maxiter=100)
            forecast = fitted.forecast(steps=len(test_df))
            preds = np.array(forecast)
        except Exception as e:
            print(f"failed ({e}), using simple forecast")
            model = SARIMAX(
                y_train,
                order=(1, 0, 0),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            fitted = model.fit(disp=False, maxiter=50)
            forecast = fitted.forecast(steps=len(test_df))
            preds = np.array(forecast)

        preds = np.nan_to_num(preds, nan=np.nanmean(y_train))

        rmse = np.sqrt(np.mean((y_test_actual - preds) ** 2))
        mae = np.mean(np.abs(y_test_actual - preds))
        ss_res = np.sum((y_test_actual - preds) ** 2)
        ss_tot = np.sum((y_test_actual - np.mean(y_test_actual)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0

        results[name] = {"rmse": rmse, "mae": mae, "r2": r2}
        print(f"RMSE={rmse:.4f}  MAE={mae:.4f}  R2={r2:.4f}")

        joblib.dump(fitted, os.path.join("models", f"sarimax_{name}.pkl"))

    joblib.dump(results, os.path.join("models", "sarimax_results.pkl"))
    print(f"\nModels saved to models/ ({len(METRIC_NAMES)} SARIMAX models)")

    return results


if __name__ == "__main__":
    train_sarimax()