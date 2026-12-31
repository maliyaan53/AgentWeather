import pandas as pd
import numpy as np
import joblib
import os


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

DRIFT_THRESHOLD = 0.3
MODEL_DRIFT_THRESHOLD = 0.5


def detect_data_drift(historical_df, recent_df):
    drift_results = {}

    for col in SOURCE_COLUMNS:
        if col not in historical_df.columns or col not in recent_df.columns:
            continue

        hist_values = historical_df[col].dropna()
        recent_values = recent_df[col].dropna()

        if len(hist_values) == 0 or len(recent_values) == 0:
            continue

        hist_mean = hist_values.mean()
        hist_std = hist_values.std()

        if hist_std == 0:
            drift_score = 0.0
        else:
            recent_mean = recent_values.mean()
            drift_score = abs(recent_mean - hist_mean) / hist_std

        drift_results[col] = {
            "drift_score": round(float(drift_score), 4),
            "historical_mean": round(float(hist_mean), 4),
            "recent_mean": round(float(recent_values.mean()), 4),
            "drifted": drift_score > DRIFT_THRESHOLD,
        }

    return drift_results


def detect_model_drift(historical_df, recent_df):
    model_drift = {}

    try:
        rf_results = joblib.load(os.path.join("models", "rf_results.pkl"))
    except FileNotFoundError:
        return model_drift

    feature_cols = joblib.load(os.path.join("models", "rf_feature_cols.pkl"))
    scaler = joblib.load(os.path.join("models", "rf_scaler.pkl"))

    target_map = {
        "temperature": "target_temperature_c_24h",
        "humidity": "target_humidity_pct_24h",
        "wind_speed": "target_wind_speed_ms_24h",
        "rain": "target_rain_1h_mm_24h",
        "aqi": "target_aqi_24h",
        "uvi": "target_uvi_24h",
    }

    for name in METRIC_NAMES:
        target_col = target_map[name]
        if target_col not in recent_df.columns:
            continue

        model_path = os.path.join("models", f"rf_{name}.pkl")
        if not os.path.exists(model_path):
            continue

        rf = joblib.load(model_path)
        available_cols = [c for c in feature_cols if c in recent_df.columns]
        X_recent = recent_df[available_cols].fillna(recent_df[available_cols].median())

        missing_cols = [c for c in feature_cols if c not in recent_df.columns]
        for mc in missing_cols:
            X_recent[mc] = 0
        X_recent = X_recent[feature_cols]

        X_scaled = scaler.transform(X_recent)
        preds = rf.predict(X_scaled)

        y_actual = recent_df[target_col].fillna(recent_df[target_col].median()).values
        current_rmse = np.sqrt(np.mean((y_actual - preds) ** 2))
        training_rmse = rf_results[name]["rmse"]

        if training_rmse == 0:
            degradation = 0.0
        else:
            degradation = (current_rmse - training_rmse) / training_rmse

        model_drift[name] = {
            "training_rmse": round(float(training_rmse), 4),
            "current_rmse": round(float(current_rmse), 4),
            "degradation": round(float(degradation), 4),
            "needs_retrain": degradation > MODEL_DRIFT_THRESHOLD,
        }

    return model_drift


def drift_agent_node(state):
    data_path = os.path.join("data", "processed", "features_historical.parquet")
    df = pd.read_parquet(data_path)

    split_point = int(len(df) * 0.7)
    historical_df = df.iloc[:split_point]
    recent_df = df.iloc[split_point:]

    data_drift = detect_data_drift(historical_df, recent_df)
    model_drift = detect_model_drift(historical_df, recent_df)

    state["data_drift"] = data_drift
    state["model_drift"] = model_drift

    drifted_features = [k for k, v in data_drift.items() if v["drifted"]]
    retrain_needed = [k for k, v in model_drift.items() if v["needs_retrain"]]

    summary = f"Data drift: {len(drifted_features)} features drifted. "
    summary += f"Model drift: {len(retrain_needed)} models need retraining."

    if retrain_needed:
        state["retrain_triggered"] = True
        summary += f" Retraining recommended for: {', '.join(retrain_needed)}"

    state["messages"].append({
        "role": "drift_agent",
        "content": summary,
    })

    return state


if __name__ == "__main__":
    data_path = os.path.join("data", "processed", "features_historical.parquet")
    df = pd.read_parquet(data_path)

    split_point = int(len(df) * 0.7)
    historical_df = df.iloc[:split_point]
    recent_df = df.iloc[split_point:]

    print(f"Historical: {len(historical_df)} rows, Recent: {len(recent_df)} rows\n")

    data_drift = detect_data_drift(historical_df, recent_df)
    print("--- Data Drift ---")
    for col, info in data_drift.items():
        status = "DRIFTED" if info["drifted"] else "OK"
        print(f"  {col:<20}: score={info['drift_score']:.4f}  [{status}]")

    model_drift = detect_model_drift(historical_df, recent_df)
    print("\n--- Model Drift ---")
    for name, info in model_drift.items():
        status = "RETRAIN" if info["needs_retrain"] else "OK"
        print(f"  {name:<15}: train_RMSE={info['training_rmse']:.4f}  "
              f"current_RMSE={info['current_rmse']:.4f}  degradation={info['degradation']:.4f}  [{status}]")