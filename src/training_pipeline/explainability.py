import pandas as pd
import numpy as np
import joblib
import os
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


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


def run_shap_analysis():
    data_path = os.path.join("data", "processed", "features_historical.parquet")
    df = pd.read_parquet(data_path)

    split_idx = int(len(df) * 0.8)
    test_df = df.iloc[split_idx:]

    feature_cols = joblib.load(os.path.join("models", "rf_feature_cols.pkl"))
    scaler = joblib.load(os.path.join("models", "rf_scaler.pkl"))

    X_test = test_df[feature_cols].fillna(test_df[feature_cols].median())
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=feature_cols,
        index=X_test.index,
    )

    sample_size = min(50, len(X_test_scaled))
    X_sample = X_test_scaled.iloc[:sample_size]

    os.makedirs(os.path.join("reports", "figures"), exist_ok=True)

    print(f"Running SHAP analysis on {sample_size} samples...")

    for target, name in zip(TARGET_COLUMNS, METRIC_NAMES):
        model_path = os.path.join("models", f"rf_{name}.pkl")
        if not os.path.exists(model_path):
            print(f"Skipping {name}: model not found")
            continue

        rf = joblib.load(model_path)
        print(f"\n{name}:")

        explainer = shap.TreeExplainer(rf)
        shap_values = explainer.shap_values(X_sample)

        mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
        feature_importance = pd.Series(mean_abs_shap, index=feature_cols)
        top_features = feature_importance.nlargest(10)

        print("  Top 10 features:")
        for feat, val in top_features.items():
            print(f"    {feat:<35}: {val:.4f}")

        fig, ax = plt.subplots(figsize=(10, 6))
        top_features_sorted = top_features.sort_values(ascending=True)
        ax.barh(range(len(top_features_sorted)), top_features_sorted.values)
        ax.set_yticks(range(len(top_features_sorted)))
        ax.set_yticklabels(top_features_sorted.index)
        ax.set_xlabel("Mean |SHAP value|")
        ax.set_title(f"Top 10 Features - {name.replace('_', ' ').title()}")
        plt.tight_layout()
        fig_path = os.path.join("reports", "figures", f"shap_{name}.png")
        plt.savefig(fig_path, dpi=150)
        plt.close()
        print(f"  Saved: {fig_path}")

    all_importance = {}
    for name in METRIC_NAMES:
        model_path = os.path.join("models", f"rf_{name}.pkl")
        if not os.path.exists(model_path):
            continue
        rf = joblib.load(model_path)
        explainer = shap.TreeExplainer(rf)
        shap_values = explainer.shap_values(X_sample)
        mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
        all_importance[name] = mean_abs_shap

    avg_importance = np.mean(list(all_importance.values()), axis=0)
    overall = pd.Series(avg_importance, index=feature_cols).nlargest(15)

    fig, ax = plt.subplots(figsize=(10, 8))
    overall_sorted = overall.sort_values(ascending=True)
    ax.barh(range(len(overall_sorted)), overall_sorted.values)
    ax.set_yticks(range(len(overall_sorted)))
    ax.set_yticklabels(overall_sorted.index)
    ax.set_xlabel("Mean |SHAP value| (averaged across all metrics)")
    ax.set_title("Overall Feature Importance - All Metrics Combined")
    plt.tight_layout()
    fig_path = os.path.join("reports", "figures", "shap_overall.png")
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"\nOverall importance saved: {fig_path}")

    print("\nSHAP analysis complete!")


if __name__ == "__main__":
    run_shap_analysis()