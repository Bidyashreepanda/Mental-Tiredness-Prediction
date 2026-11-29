"""Model building with automated multi-criteria champion selection (regression).

Step 1  Train all configured regressors (Optuna search + K-fold CV per model).
Step 2  Measure the criteria per model:
        model size (MB), training time (s), prediction time (ms),
        training RMSE, validation (CV) RMSE, RMSE gap (%).
Step 3  Apply selection rules:
        - RMSE gap must be strictly below the configured threshold
        - lower validation RMSE preferred
        - smaller size / lower training time / lower prediction time preferred
Step 4  Select the champion automatically and write reports/model_selection.json.

RMSE gap (%) = (validation RMSE - training RMSE) / validation RMSE * 100.
A big gap means the model fits the training data much better than unseen
data, which is overfitting.

The test set is NEVER read here. Final evaluation happens in model_evaluation.py.
"""
from pathlib import Path
import json
import os
import shutil
import time
import warnings

# Set before importing scikit-learn/joblib components.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
import yaml

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

X_TRAIN_PATH = Path("data/processed/X_train.csv")
Y_TRAIN_PATH = Path("data/processed/y_train.csv")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
SELECTION_PATH = REPORTS_DIR / "model_selection.json"
COMPARISON_CSV_PATH = REPORTS_DIR / "model_comparison.csv"
COMPARISON_MD_PATH = REPORTS_DIR / "model_comparison.md"
TARGET = "mental_tiredness_score"

DISPLAY_NAMES = {
    "Ridge": "Ridge",
    "Lasso": "Lasso",
    "ElasticNet": "Elastic Net",
    "KNN": "KNN",
    "DecisionTree": "Decision Tree",
    "SVR": "SVR",
    "RandomForest": "Random Forest",
    "ExtraTrees": "Extra Trees",
    "GradientBoosting": "Gradient Boosting",
    "HistGradientBoosting": "Hist Gradient Boosting",
}

LINEAR_MODELS = {"Ridge", "Lasso", "ElasticNet"}

SCORING = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
}


# --------------------------------------------------------------------------
# Search space / pipeline construction (from mental_tiredness_10_models_hpt.py)
# --------------------------------------------------------------------------
def suggest_params(model_name, trial):
    """Return ONE flat dict: scaler_type + model hyperparameters.

    This is exactly what study.best_params contains, so the final model can
    be rebuilt from it with build_pipeline().
    """
    p = {"scaler_type": trial.suggest_categorical("scaler_type", ["standard", "minmax"])}

    if model_name == "Ridge":
        p["alpha"] = trial.suggest_float("alpha", 1e-3, 1e3, log=True)
        p["solver"] = trial.suggest_categorical("solver", ["auto", "svd", "cholesky", "lsqr"])
        p["poly_degree"] = trial.suggest_int("poly_degree", 1, 2)
    elif model_name == "Lasso":
        p["alpha"] = trial.suggest_float("alpha", 1e-4, 10.0, log=True)
        p["poly_degree"] = trial.suggest_int("poly_degree", 1, 2)
    elif model_name == "ElasticNet":
        p["alpha"] = trial.suggest_float("alpha", 1e-4, 10.0, log=True)
        p["l1_ratio"] = trial.suggest_float("l1_ratio", 0.05, 0.95)
        p["poly_degree"] = trial.suggest_int("poly_degree", 1, 2)
    elif model_name == "KNN":
        p["n_neighbors"] = trial.suggest_int("n_neighbors", 3, 51, step=2)
        p["weights"] = trial.suggest_categorical("weights", ["uniform", "distance"])
        p["p"] = trial.suggest_int("p", 1, 3)
    elif model_name == "DecisionTree":
        p["criterion"] = trial.suggest_categorical(
            "criterion", ["squared_error", "friedman_mse", "absolute_error"]
        )
        p["max_depth"] = trial.suggest_int("max_depth", 2, 30)
        p["min_samples_split"] = trial.suggest_int("min_samples_split", 2, 30)
        p["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 1, 30)
        p["max_features"] = trial.suggest_categorical("max_features", [None, "sqrt", "log2"])
    elif model_name == "SVR":
        p["kernel"] = trial.suggest_categorical("kernel", ["linear", "rbf"])
        p["C"] = trial.suggest_float("C", 1e-2, 1e2, log=True)
        p["epsilon"] = trial.suggest_float("epsilon", 1e-2, 1.0, log=True)
        if p["kernel"] == "rbf":
            p["gamma"] = trial.suggest_float("gamma", 1e-4, 1e-1, log=True)
    elif model_name in ("RandomForest", "ExtraTrees"):
        p["n_estimators"] = trial.suggest_int("n_estimators", 100, 400, step=50)
        p["max_depth"] = trial.suggest_int("max_depth", 5, 30)
        p["min_samples_split"] = trial.suggest_int("min_samples_split", 2, 20)
        p["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 1, 20)
        p["max_features"] = trial.suggest_categorical("max_features", ["sqrt", "log2", None])
        p["bootstrap"] = trial.suggest_categorical("bootstrap", [True, False])
    elif model_name == "GradientBoosting":
        p["n_estimators"] = trial.suggest_int("n_estimators", 100, 400, step=50)
        p["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
        p["max_depth"] = trial.suggest_int("max_depth", 2, 8)
        p["min_samples_split"] = trial.suggest_int("min_samples_split", 2, 20)
        p["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 1, 20)
        p["max_features"] = trial.suggest_categorical("max_features", ["sqrt", "log2", None])
        p["subsample"] = trial.suggest_float("subsample", 0.5, 1.0)
    elif model_name == "HistGradientBoosting":
        p["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
        p["max_iter"] = trial.suggest_int("max_iter", 100, 500, step=50)
        p["max_depth"] = trial.suggest_int("max_depth", 3, 12)
        p["max_leaf_nodes"] = trial.suggest_int("max_leaf_nodes", 15, 63)
        p["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 5, 50)
        p["l2_regularization"] = trial.suggest_float("l2_regularization", 1e-4, 10.0, log=True)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return p


def build_preprocessor(scaler_type, num_cols, cat_cols):
    scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", scaler),
    ])
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    transformers = [("num", num_pipeline, num_cols)]
    if cat_cols:
        transformers.append(("cat", cat_pipeline, cat_cols))
    return ColumnTransformer(transformers)


def build_model(name, p, random_state):
    if name == "Ridge":
        return Ridge(alpha=p["alpha"], solver=p["solver"])
    if name == "Lasso":
        return Lasso(alpha=p["alpha"], max_iter=20000, random_state=random_state)
    if name == "ElasticNet":
        return ElasticNet(alpha=p["alpha"], l1_ratio=p["l1_ratio"],
                          max_iter=20000, random_state=random_state)
    if name == "KNN":
        return KNeighborsRegressor(n_neighbors=p["n_neighbors"], weights=p["weights"], p=p["p"])
    if name == "DecisionTree":
        return DecisionTreeRegressor(
            criterion=p["criterion"], max_depth=p["max_depth"],
            min_samples_split=p["min_samples_split"], min_samples_leaf=p["min_samples_leaf"],
            max_features=p["max_features"], random_state=random_state)
    if name == "SVR":
        return SVR(kernel=p["kernel"], C=p["C"], epsilon=p["epsilon"],
                   gamma=p.get("gamma", "scale"), cache_size=1000)
    if name in ("RandomForest", "ExtraTrees"):
        cls = RandomForestRegressor if name == "RandomForest" else ExtraTreesRegressor
        return cls(
            n_estimators=p["n_estimators"], max_depth=p["max_depth"],
            min_samples_split=p["min_samples_split"], min_samples_leaf=p["min_samples_leaf"],
            max_features=p["max_features"], bootstrap=p["bootstrap"],
            random_state=random_state, n_jobs=1)
    if name == "GradientBoosting":
        return GradientBoostingRegressor(
            n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
            max_depth=p["max_depth"], min_samples_split=p["min_samples_split"],
            min_samples_leaf=p["min_samples_leaf"], max_features=p["max_features"],
            subsample=p["subsample"], random_state=random_state)
    if name == "HistGradientBoosting":
        return HistGradientBoostingRegressor(
            learning_rate=p["learning_rate"], max_iter=p["max_iter"],
            max_depth=p["max_depth"], max_leaf_nodes=p["max_leaf_nodes"],
            min_samples_leaf=p["min_samples_leaf"], l2_regularization=p["l2_regularization"],
            random_state=random_state)
    raise ValueError(f"Unknown model: {name}")


def build_pipeline(model_name, p, num_cols, cat_cols, random_state=42):
    return Pipeline([
        ("Preprocessor", build_preprocessor(p["scaler_type"], num_cols, cat_cols)),
        # degree=1 is an identity step; only the linear models tune degree 2.
        ("Poly", PolynomialFeatures(degree=p.get("poly_degree", 1), include_bias=False)),
        ("Model", build_model(model_name, p, random_state)),
    ])


# --------------------------------------------------------------------------
# Step 2: criteria measurement helpers
# --------------------------------------------------------------------------
def rmse_of(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def fit_with_timing(model_name, params, num_cols, cat_cols, X, y, repeats, random_state=42):
    """Fit the final pipeline `repeats` times; return last fitted model and
    the median wall-clock fit time in seconds."""
    times = []
    pipeline = None
    for _ in range(max(1, repeats)):
        pipeline = build_pipeline(model_name, params, num_cols, cat_cols, random_state)
        start = time.perf_counter()
        pipeline.fit(X, y)
        times.append(time.perf_counter() - start)
    return pipeline, float(np.median(times))


def measure_prediction_ms(model, X, n_samples, repeats, seed):
    """Median latency (ms) of ONE single-row prediction.

    Uses rows from the TRAINING data only; the test set is never touched.
    """
    sample = X.sample(n=min(n_samples, len(X)), random_state=seed)
    rows = [sample.iloc[[i]] for i in range(len(sample))]

    for row in rows[:3]:  # warm-up (lazy init, caches)
        model.predict(row)

    per_repeat_ms = []
    for _ in range(max(1, repeats)):
        start = time.perf_counter()
        for row in rows:
            model.predict(row)
        per_repeat_ms.append((time.perf_counter() - start) / len(rows) * 1000.0)
    return float(np.median(per_repeat_ms))


def file_size_mb(path):
    return os.path.getsize(path) / (1024 * 1024)


# --------------------------------------------------------------------------
# Step 3 + 4: selection logic
# --------------------------------------------------------------------------
def _normalise(values):
    lo, hi = min(values.values()), max(values.values())
    if hi - lo < 1e-12:
        return {k: 0.0 for k in values}
    return {k: (v - lo) / (hi - lo) for k, v in values.items()}


def select_champion(results, cfg):
    """Apply the selection rules. Mutates `results` with eligibility/status
    fields and returns (champion_name, explanation, fallback_used, ranked)."""
    gap_limit = float(cfg["max_rmse_gap_pct"])
    tolerance = float(cfg["rmse_tolerance_pct"])
    weights = cfg["weights"]

    # Rule 1: gap must be STRICTLY below the limit.
    for r in results.values():
        r["eligible"] = bool(r["rmse_gap_pct"] < gap_limit)

    eligible = {n: r for n, r in results.items() if r["eligible"]}
    fallback_used = False

    if not eligible:
        mode = cfg.get("fallback_if_none_eligible", "smallest_gap")
        if mode == "error":
            raise RuntimeError(f"No model has an RMSE gap strictly below {gap_limit}%.")
        warnings.warn("No eligible model; falling back to smallest RMSE gap.")
        fallback_used = True
        eligible = dict(results)

    # Rule 2: lowest validation RMSE first. Models within `tolerance` percent
    # of the best validation RMSE are finalists.
    best_rmse = min(r["validation_rmse"] for r in eligible.values())
    if fallback_used:
        smallest_gap = min(r["rmse_gap_pct"] for r in eligible.values())
        finalists = {
            n: r for n, r in eligible.items()
            if r["rmse_gap_pct"] - smallest_gap < 1e-9
        }
    else:
        finalists = {
            n: r for n, r in eligible.items()
            if (r["validation_rmse"] - best_rmse) / best_rmse * 100.0 <= tolerance + 1e-9
        }

    # Rules 3-5: smaller size, lower training time, lower prediction time.
    norm_size = _normalise({n: r["model_size_mb"] for n, r in finalists.items()})
    norm_train = _normalise({n: r["training_time_seconds"] for n, r in finalists.items()})
    norm_pred = _normalise({n: r["prediction_time_ms"] for n, r in finalists.items()})

    for n, r in finalists.items():
        r["selection_cost"] = float(
            weights["model_size_mb"] * norm_size[n]
            + weights["training_time_seconds"] * norm_train[n]
            + weights["prediction_time_ms"] * norm_pred[n]
        )

    # Lowest cost wins; ties -> lower validation RMSE -> name (deterministic).
    ranked = sorted(
        finalists,
        key=lambda n: (
            round(finalists[n]["selection_cost"], 12),
            finalists[n]["validation_rmse"],
            n,
        ),
    )
    champion = ranked[0]

    for n, r in results.items():
        if n == champion:
            r["status"] = "champion"
        elif n in finalists:
            r["status"] = "finalist_runner_up"
        elif r["eligible"]:
            r["status"] = "eligible_but_below_rmse_tolerance"
        else:
            r["status"] = f"rejected_rmse_gap_>={gap_limit}%"

    for rank, n in enumerate(ranked, start=1):
        results[n]["finalist_rank"] = rank

    rule_text = (
        "no model met the gap rule, so smallest gap was used"
        if fallback_used
        else f"passed gap rule (< {gap_limit}%)"
    )
    explanation = (
        f"{DISPLAY_NAMES[champion]} selected: {rule_text}; "
        f"{len(finalists)} finalist(s) within {tolerance}% of best validation "
        f"RMSE ({best_rmse:.4f}); lowest weighted size/train-time/predict-time cost."
    )
    return champion, explanation, fallback_used, ranked


def write_comparison_reports(results, model_names, champion):
    rows = []
    for name in model_names:
        r = results[name]
        rows.append({
            "Model": DISPLAY_NAMES[name],
            "Size MB": round(r["model_size_mb"], 4),
            "Train time s": round(r["training_time_seconds"], 4),
            "Predict ms": round(r["prediction_time_ms"], 4),
            "Train RMSE": round(r["training_rmse"], 4),
            "Val RMSE": round(r["validation_rmse"], 4),
            "Val MAE": round(r["validation_mae"], 4),
            "Val R2": round(r["validation_r2"], 4),
            "Gap %": round(r["rmse_gap_pct"], 2),
            "Eligible": "Yes" if r["eligible"] else "No",
            "Status": r["status"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(COMPARISON_CSV_PATH, index=False)

    header = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join(["---"] * len(df.columns)) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.values]
    md = "\n".join(
        ["# Model Comparison", "", header, sep, *body, "",
         f"**Champion:** {DISPLAY_NAMES[champion]}", ""]
    )
    COMPARISON_MD_PATH.write_text(md, encoding="utf-8")
    return df


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    with open("params.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    sel_cfg = config["selection"]
    meas_cfg = config["measurement"]
    gap_limit = float(sel_cfg["max_rmse_gap_pct"])
    use_penalty = bool(sel_cfg.get("gap_penalty_in_search", True))
    penalty_weight = float(sel_cfg.get("gap_penalty_weight", 1.0))

    model_names = list(config["models"])
    unknown = [m for m in model_names if m not in DISPLAY_NAMES]
    if unknown:
        raise ValueError(f"Unknown model(s) in params.yaml: {unknown}")

    X_train = pd.read_csv(X_TRAIN_PATH)
    y_train = pd.read_csv(Y_TRAIN_PATH)[TARGET].astype(float)

    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    cat_cols = X_train.select_dtypes(exclude="number").columns.tolist()
    print(f"Numeric features: {len(num_cols)} | Categorical features: {len(cat_cols)}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    random_state = int(config["random_state"])
    cv_folds = int(config["cv_folds"])
    slow_cv_folds = int(config.get("slow_model_cv_folds", 3))  # SVR is slow
    cv_n_jobs = int(config.get("cv_n_jobs", -1))
    n_trials = int(config["n_trials"])

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", None)
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config["experiment_name"])

    results = {}

    # ---------------- Step 1 + 2: train all models, measure criteria -------
    for model_name in model_names:
        print(f"\n--- Optimizing {model_name} ({n_trials} trials) ---")
        folds = slow_cv_folds if model_name == "SVR" else cv_folds

        with mlflow.start_run(run_name=model_name):
            mlflow.set_tag("algorithm", model_name)
            mlflow.log_param("model_name", model_name)
            mlflow.log_param("n_trials", n_trials)
            mlflow.log_param("cv_folds", folds)
            mlflow.log_param("random_state", random_state)
            mlflow.log_param("max_rmse_gap_pct", gap_limit)

            def objective(trial, model_name=model_name, folds=folds):
                params = suggest_params(model_name, trial)
                candidate = build_pipeline(model_name, params, num_cols, cat_cols, random_state)
                cv = KFold(n_splits=folds, shuffle=True, random_state=random_state)
                cv_result = cross_validate(
                    candidate, X_train, y_train, scoring=SCORING, cv=cv,
                    n_jobs=cv_n_jobs, return_train_score=True,
                )
                # sklearn returns negative errors (higher is better); flip them.
                val_rmse = float(-cv_result["test_rmse"].mean())
                train_rmse = float(-cv_result["train_rmse"].mean())
                val_mae = float(-cv_result["test_mae"].mean())
                val_r2 = float(cv_result["test_r2"].mean())
                gap_pct = (val_rmse - train_rmse) / val_rmse * 100.0

                # Steer the search away from overfit configurations.
                objective_value = val_rmse
                if use_penalty and gap_pct >= gap_limit:
                    objective_value = val_rmse * (
                        1.0 + penalty_weight * (gap_pct - gap_limit + 1.0) / 100.0
                    )

                trial.set_user_attr("cv_validation_rmse", val_rmse)
                trial.set_user_attr("cv_training_rmse", train_rmse)
                trial.set_user_attr("cv_validation_mae", val_mae)
                trial.set_user_attr("cv_validation_r2", val_r2)
                trial.set_user_attr("cv_gap_pct", gap_pct)

                with mlflow.start_run(
                    run_name=f"{model_name}_trial_{trial.number}", nested=True
                ):
                    mlflow.log_params(params)
                    mlflow.log_metric("cv_rmse", val_rmse)
                    mlflow.log_metric("cv_train_rmse", train_rmse)
                    mlflow.log_metric("cv_mae", val_mae)
                    mlflow.log_metric("cv_r2", val_r2)
                    mlflow.log_metric("cv_gap_pct", gap_pct)
                    mlflow.log_metric("objective_value", float(objective_value))

                return float(objective_value)

            study = optuna.create_study(
                direction="minimize",
                sampler=optuna.samplers.TPESampler(seed=random_state),
            )
            search_start = time.time()
            study.optimize(objective, n_trials=n_trials)
            search_time = time.time() - search_start

            best_params = dict(study.best_params)
            best_attrs = study.best_trial.user_attrs
            best_cv_rmse = float(best_attrs["cv_validation_rmse"])
            best_cv_mae = float(best_attrs["cv_validation_mae"])
            best_cv_r2 = float(best_attrs["cv_validation_r2"])

            # Final model on the full training set, timed.
            final_pipeline, train_time = fit_with_timing(
                model_name, best_params, num_cols, cat_cols, X_train, y_train,
                int(meas_cfg["training_time_repeats"]),
                random_state=random_state,
            )

            model_path = MODELS_DIR / f"{model_name}.pkl"
            joblib.dump(final_pipeline, model_path)
            size_mb = file_size_mb(model_path)

            # Training RMSE: final model on the data it was fitted on.
            train_rmse = rmse_of(y_train, final_pipeline.predict(X_train))
            # Validation RMSE: K-fold CV RMSE of the best configuration.
            val_rmse = best_cv_rmse
            gap_pct = (val_rmse - train_rmse) / val_rmse * 100.0

            pred_ms = measure_prediction_ms(
                final_pipeline, X_train,
                int(meas_cfg["prediction_n_samples"]),
                int(meas_cfg["prediction_repeats"]),
                random_state,
            )

            mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
            mlflow.log_metrics({
                "best_cv_rmse": best_cv_rmse,
                "best_cv_mae": best_cv_mae,
                "best_cv_r2": best_cv_r2,
                "training_rmse": train_rmse,
                "validation_rmse": val_rmse,
                "rmse_gap_pct": gap_pct,
                "model_size_mb": size_mb,
                "training_time_seconds": train_time,
                "prediction_time_ms": pred_ms,
                "search_time_seconds": float(search_time),
            })
            mlflow.log_artifact(str(model_path), artifact_path="models")
            mlflow.sklearn.log_model(
                final_pipeline,
                name=f"{model_name}_mental_tiredness_model",
                serialization_format="cloudpickle",
            )

            results[model_name] = {
                "best_params": best_params,
                "model_size_mb": float(size_mb),
                "training_time_seconds": float(train_time),
                "prediction_time_ms": float(pred_ms),
                "training_rmse": float(train_rmse),
                "validation_rmse": float(val_rmse),
                "validation_mae": best_cv_mae,
                "validation_r2": best_cv_r2,
                "rmse_gap_pct": float(gap_pct),
                "search_time_seconds": float(search_time),
                "model_path": str(model_path).replace("\\", "/"),
            }

            print(
                f"{model_name}: val RMSE={val_rmse:.4f} train RMSE={train_rmse:.4f} "
                f"gap={gap_pct:.2f}% size={size_mb:.3f}MB "
                f"fit={train_time:.3f}s predict={pred_ms:.3f}ms"
            )

    # ---------------- Step 3 + 4: rules and automatic champion ------------
    champion, explanation, fallback_used, ranked = select_champion(results, sel_cfg)

    champion_path = MODELS_DIR / "model.pkl"
    shutil.copy2(MODELS_DIR / f"{champion}.pkl", champion_path)

    champ = results[champion]
    selection = dict(results)  # per-model entries stay at top level
    selection["champion"] = {
        # Keys read by model_evaluation.py:
        "model_name": champion,
        "best_cv_rmse": champ["validation_rmse"],
        "display_name": DISPLAY_NAMES[champion],
        "criteria": {
            "model_size_mb": champ["model_size_mb"],
            "training_time_seconds": champ["training_time_seconds"],
            "prediction_time_ms": champ["prediction_time_ms"],
            "training_rmse": champ["training_rmse"],
            "validation_rmse": champ["validation_rmse"],
            "validation_mae": champ["validation_mae"],
            "validation_r2": champ["validation_r2"],
            "rmse_gap_pct": champ["rmse_gap_pct"],
        },
        "explanation": explanation,
    }
    selection["champion_model_path"] = str(champion_path).replace("\\", "/")
    selection["selection_policy"] = {
        "max_rmse_gap_pct (strictly below)": gap_limit,
        "rmse_tolerance_pct": float(sel_cfg["rmse_tolerance_pct"]),
        "weights": sel_cfg["weights"],
        "fallback_used": fallback_used,
        "finalist_ranking": ranked,
        "models_compared": model_names,
        "selection_data": "training data only (CV validation); test set untouched",
    }

    with open(SELECTION_PATH, "w", encoding="utf-8") as file:
        json.dump(selection, file, indent=4)

    comparison = write_comparison_reports(results, model_names, champion)

    with mlflow.start_run(run_name="champion_selection"):
        mlflow.log_param("champion_model", champion)
        mlflow.log_param("fallback_used", fallback_used)
        mlflow.log_metrics({
            "champion_validation_rmse": champ["validation_rmse"],
            "champion_training_rmse": champ["training_rmse"],
            "champion_rmse_gap_pct": champ["rmse_gap_pct"],
            "champion_model_size_mb": champ["model_size_mb"],
            "champion_training_time_seconds": champ["training_time_seconds"],
            "champion_prediction_time_ms": champ["prediction_time_ms"],
        })
        mlflow.log_artifact(str(SELECTION_PATH))
        mlflow.log_artifact(str(COMPARISON_CSV_PATH))
        mlflow.log_artifact(str(COMPARISON_MD_PATH))

    print("\n=== Model comparison ===")
    print(comparison.drop(columns=["Status"]).to_string(index=False))
    print(f"\nChampion: {DISPLAY_NAMES[champion]}")
    print(explanation)
    print(f"Champion model saved to: {champion_path}")
    print(f"Selection details: {SELECTION_PATH}")
    print(f"Comparison report: {COMPARISON_CSV_PATH} / {COMPARISON_MD_PATH}")


if __name__ == "__main__":
    main()
