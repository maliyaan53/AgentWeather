import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler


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


def prepare_data(df):
    feature_cols = [c for c in df.columns if c not in FEATURE_EXCLUDE]
    numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    X = df[numeric_cols].copy()
    X = X.fillna(X.median())
    return X, numeric_cols


def train_random_forest():
    data_path = os.path.join("data", "processed", "features_historical.parquet")
    df = pd.read_parquet(data_path)
    print(f"Loaded {len(df)} rows")

    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    print(f"Train: {len(train_df)} rows, Test: {len(test_df)} rows")

    X_train, feature_cols = prepare_data(train_df)
    X_test, _ = prepare_data(test_df)

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=feature_cols,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=feature_cols,
        index=X_test.index,
    )

    os.makedirs("models", exist_ok=True)
    results = {}

    print("\n--- Random Forest Results ---")
    for target, name in zip(TARGET_COLUMNS, METRIC_NAMES):
        y_train = train_df[target].fillna(train_df[target].median())
        y_test = test_df[target].fillna(test_df[target].median())

        rf = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        rf.fit(X_train_scaled, y_train)
        preds = rf.predict(X_test_scaled)

        rmse = np.sqrt(np.mean((y_test - preds) ** 2))
        mae = np.mean(np.abs(y_test - preds))
        ss_res = np.sum((y_test - preds) ** 2)
        ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0

        results[name] = {"rmse": rmse, "mae": mae, "r2": r2}
        print(f"{name:>15}: RMSE={rmse:.4f}  MAE={mae:.4f}  R2={r2:.4f}")

        joblib.dump(rf, os.path.join("models", f"rf_{name}.pkl"))

    joblib.dump(scaler, os.path.join("models", "rf_scaler.pkl"))
    joblib.dump(feature_cols, os.path.join("models", "rf_feature_cols.pkl"))
    joblib.dump(results, os.path.join("models", "rf_results.pkl"))
    print(f"\nModels saved to models/ ({len(METRIC_NAMES)} models + scaler)")

    return results


if __name__ == "__main__":
    train_random_forest()