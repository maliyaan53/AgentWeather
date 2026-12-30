import pandas as pd
import numpy as np
import joblib
import os
import json


METRIC_NAMES = [
    "temperature",
    "humidity",
    "wind_speed",
    "rain",
    "aqi",
    "uvi",
]


def load_results():
    models_dir = "models"
    all_results = {}

    for model_name in ["baseline", "rf", "sarimax", "lstm"]:
        path = os.path.join(models_dir, f"{model_name}_results.pkl")
        if os.path.exists(path):
            all_results[model_name] = joblib.load(path)
            print(f"Loaded {model_name} results")
        else:
            print(f"Warning: {model_name} results not found at {path}")

    return all_results


def find_best_model(all_results):
    best_models = {}

    for metric in METRIC_NAMES:
        best_name = None
        best_rmse = float("inf")

        for model_name, results in all_results.items():
            if metric in results:
                rmse = results[metric]["rmse"]
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_name = model_name

        best_models[metric] = {
            "model": best_name,
            "rmse": best_rmse,
            "mae": all_results[best_name][metric]["mae"],
            "r2": all_results[best_name][metric]["r2"],
        }

    return best_models


def print_comparison_table(all_results):
    print("\n" + "=" * 80)
    print("MODEL COMPARISON TABLE")
    print("=" * 80)

    header = f"{'Metric':<15}"
    for model_name in ["baseline", "rf", "sarimax", "lstm"]:
        header += f"{'|':>2} {model_name:^20}"
    print(header)
    print("-" * 80)

    for metric in METRIC_NAMES:
        row = f"{metric:<15}"
        best_rmse = float("inf")
        for model_name in ["baseline", "rf", "sarimax", "lstm"]:
            if model_name in all_results and metric in all_results[model_name]:
                rmse = all_results[model_name][metric]["rmse"]
                if rmse < best_rmse:
                    best_rmse = rmse

        for model_name in ["baseline", "rf", "sarimax", "lstm"]:
            if model_name in all_results and metric in all_results[model_name]:
                r = all_results[model_name][metric]
                marker = " *" if r["rmse"] == best_rmse else "  "
                row += f"| RMSE={r['rmse']:.2f}{marker} "
            else:
                row += f"| {'N/A':^18} "
        print(row)

    print("-" * 80)
    print("* = best model for that metric\n")


def print_r2_table(all_results):
    print("\nR-SQUARED COMPARISON")
    print("-" * 70)
    header = f"{'Metric':<15}"
    for model_name in ["baseline", "rf", "sarimax", "lstm"]:
        header += f"| {model_name:^12}"
    print(header)
    print("-" * 70)

    for metric in METRIC_NAMES:
        row = f"{metric:<15}"
        for model_name in ["baseline", "rf", "sarimax", "lstm"]:
            if model_name in all_results and metric in all_results[model_name]:
                r2 = all_results[model_name][metric]["r2"]
                row += f"| {r2:^12.4f}"
            else:
                row += f"| {'N/A':^12}"
        print(row)
    print("-" * 70)


def save_comparison(all_results, best_models):
    os.makedirs("reports", exist_ok=True)

    comparison = {
        "all_results": {},
        "best_models": best_models,
    }
    for model_name, results in all_results.items():
        comparison["all_results"][model_name] = {}
        for metric, scores in results.items():
            comparison["all_results"][model_name][metric] = {
                "rmse": float(scores["rmse"]),
                "mae": float(scores["mae"]),
                "r2": float(scores["r2"]),
            }

    output_path = os.path.join("reports", "model_comparison.json")
    with open(output_path, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"Comparison saved to {output_path}")

    joblib.dump(best_models, os.path.join("models", "best_models.pkl"))
    print("Best models info saved to models/best_models.pkl")


def run_evaluation():
    all_results = load_results()

    if len(all_results) == 0:
        print("No model results found. Train models first.")
        return

    print_comparison_table(all_results)
    print_r2_table(all_results)

    best_models = find_best_model(all_results)

    print("\nBEST MODEL PER METRIC")
    print("-" * 50)
    for metric, info in best_models.items():
        print(f"{metric:<15}: {info['model']:<10} (RMSE={info['rmse']:.4f}, R2={info['r2']:.4f})")

    save_comparison(all_results, best_models)

    return all_results, best_models


if __name__ == "__main__":
    run_evaluation()