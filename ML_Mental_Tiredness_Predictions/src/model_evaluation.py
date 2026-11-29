
from pathlib import Path
import json
import os

import joblib
import matplotlib

matplotlib.use("Agg")  # no pop-up windows; the figure is saved to a file
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    explained_variance_score,
    max_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

X_TEST_PATH = Path("data/processed/X_test.csv")
Y_TEST_PATH = Path("data/processed/y_test.csv")
MODELS_DIR = Path("models")
SELECTION_PATH = Path("reports/model_selection.json")
COMPARISON_CSV_PATH = Path("reports/model_comparison.csv")
METRICS_PATH = Path("reports/metrics.json")
DETAILS_PATH = Path("reports/evaluation_details.json")
PLOT_PATH = Path("reports/champion_diagnostics.png")
TARGET = "mental_tiredness_score"


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    return {
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "mse": float(mse),
        "r2": float(r2_score(y_test, predictions)),
        "median_ae": float(median_absolute_error(y_test, predictions)),
        "explained_variance": float(explained_variance_score(y_test, predictions)),
        "max_error": float(max_error(y_test, predictions)),
        "mape": float(mean_absolute_percentage_error(y_test, predictions)),
    }


def save_diagnostic_plot(model, X_test, y_test, title, path):
    """Actual-vs-predicted and residual plots for the champion."""
    y_pred = np.asarray(model.predict(X_test))
    y_true = np.asarray(y_test)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(y_true, y_pred, s=8, alpha=0.5)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    axes[0].plot(lims, lims, "r--")
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted")
    axes[0].set_title(f"{title}: Actual vs Predicted")

    residuals = y_true - y_pred
    axes[1].scatter(y_pred, residuals, s=8, alpha=0.5)
    axes[1].axhline(0, color="r", linestyle="--")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Residual")
    axes[1].set_title(f"{title}: Residuals")

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    with open("params.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    model_names = list(config["models"])

    X_test = pd.read_csv(X_TEST_PATH)
    y_test = pd.read_csv(Y_TEST_PATH)[TARGET].astype(float)

    with open(SELECTION_PATH, "r", encoding="utf-8") as file:
        selection = json.load(file)

    champion_info = selection["champion"]
    champion_name = champion_info["model_name"]
    champion = joblib.load(Path(selection["champion_model_path"]))
    criteria = champion_info["criteria"]
    policy = selection["selection_policy"]

    # Test metrics for ALL candidates are for comparison/reporting only.
    # They are never used to pick or change the champion.
    all_results = {}
    for model_name in model_names:
        model = joblib.load(MODELS_DIR / f"{model_name}.pkl")
        all_results[model_name] = evaluate_model(model, X_test, y_test)

    champion_metrics = all_results[champion_name]
    test_rmse = champion_metrics["rmse"]
    val_rmse = criteria["validation_rmse"]

    # Flat, numeric-only file so `dvc metrics show` stays readable.
    metrics = {
        "rmse": champion_metrics["rmse"],
        "mae": champion_metrics["mae"],
        "r2": champion_metrics["r2"],
        "median_ae": champion_metrics["median_ae"],
        "explained_variance": champion_metrics["explained_variance"],
        "max_error": champion_metrics["max_error"],
        "champion_cv_rmse": champion_info["best_cv_rmse"],
        "champion_training_rmse": criteria["training_rmse"],
        "champion_validation_rmse": criteria["validation_rmse"],
        "champion_rmse_gap_pct": criteria["rmse_gap_pct"],
        "champion_model_size_mb": criteria["model_size_mb"],
        "champion_training_time_seconds": criteria["training_time_seconds"],
        "champion_prediction_time_ms": criteria["prediction_time_ms"],
        # Positive = test is worse than CV predicted.
        "test_vs_validation_rmse_gap_pct": (test_rmse - val_rmse) / val_rmse * 100.0,
    }

    # Everything else (names, per-model comparison).
    details = {
        "champion_model": champion_name,
        "selection_basis": (
            "automated multi-criteria selection: RMSE gap strictly below "
            f"{policy['max_rmse_gap_pct (strictly below)']}%, then lowest validation "
            "RMSE (within tolerance), then smaller model size, lower training "
            "time and lower prediction time"
        ),
        "selection_explanation": champion_info["explanation"],
        "selection_policy": policy,
        "selection_comparison": {
            name: {
                k: selection[name][k]
                for k in (
                    "model_size_mb",
                    "training_time_seconds",
                    "prediction_time_ms",
                    "training_rmse",
                    "validation_rmse",
                    "rmse_gap_pct",
                    "eligible",
                    "status",
                )
            }
            for name in model_names
        },
        "all_models_test_metrics": all_results,
        "champion_test_metrics": champion_metrics,
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)
    with open(DETAILS_PATH, "w", encoding="utf-8") as file:
        json.dump(details, file, indent=4)

    save_diagnostic_plot(champion, X_test, y_test, champion_name, PLOT_PATH)

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", None)
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config["experiment_name"])
    with mlflow.start_run(run_name="champion_evaluation"):
        mlflow.log_param("champion_model", champion_name)
        mlflow.log_param("selection_method", "multi_criteria_gap_rmse_size_time")
        mlflow.log_metrics({
            "test_rmse": champion_metrics["rmse"],
            "test_mae": champion_metrics["mae"],
            "test_r2": champion_metrics["r2"],
            "test_median_ae": champion_metrics["median_ae"],
            "test_explained_variance": champion_metrics["explained_variance"],
            "test_max_error": champion_metrics["max_error"],
            "test_vs_validation_rmse_gap_pct": metrics["test_vs_validation_rmse_gap_pct"],
            "champion_training_rmse": criteria["training_rmse"],
            "champion_validation_rmse": criteria["validation_rmse"],
            "champion_rmse_gap_pct": criteria["rmse_gap_pct"],
            "champion_model_size_mb": criteria["model_size_mb"],
            "champion_training_time_seconds": criteria["training_time_seconds"],
            "champion_prediction_time_ms": criteria["prediction_time_ms"],
        })
        mlflow.log_artifact(str(METRICS_PATH))
        mlflow.log_artifact(str(DETAILS_PATH))
        mlflow.log_artifact(str(SELECTION_PATH))
        mlflow.log_artifact(str(PLOT_PATH))
        if COMPARISON_CSV_PATH.exists():
            mlflow.log_artifact(str(COMPARISON_CSV_PATH))

    print(f"Champion model: {champion_name}")
    print(f"Why: {champion_info['explanation']}")
    print(f"Validation RMSE: {val_rmse:.4f}  Gap: {criteria['rmse_gap_pct']:.2f}%")
    print(f"Test RMSE: {champion_metrics['rmse']:.4f}")
    print(f"Test MAE:  {champion_metrics['mae']:.4f}")
    print(f"Test R2:   {champion_metrics['r2']:.4f}")
    print(f"Metrics saved to: {METRICS_PATH}")


if __name__ == "__main__":
    main()
