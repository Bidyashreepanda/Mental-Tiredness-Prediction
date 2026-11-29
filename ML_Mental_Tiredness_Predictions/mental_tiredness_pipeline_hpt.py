import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
import optuna
# pip install optuna-integration[mlflow]
from optuna.integration.mlflow import MLflowCallback

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import time

import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"  # or 1

import warnings
warnings.filterwarnings("ignore")



RANDOM_STATE = 42
import glob
CSV_PATH = glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "mental_tiredness_score_prediction_dataset*"))[0]
print("Using:", CSV_PATH)
TARGET = "mental_tiredness_score"

# Load Dataset
data = pd.read_csv(CSV_PATH)

# Data Cleaning
data.columns = data.columns.str.strip().str.lower().str.replace(" ", "_")
data = data.drop_duplicates()

# Feature Engineering (from Sprint 3)
data["deep_sleep_hours"] = data["sleep_hours"] * (data["deep_sleep_pct"] / 100.0)
data["workload_intensity"] = data["workload_score"] * data["context_switch_count"]

# Segregate features and Target
X = data.drop(TARGET, axis=1)
y = data[TARGET]

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()

# Train / Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)


# Preprocessor builder (scaler is tunable, categoricals are one-hot encoded)
def build_preprocessor(scaler_type):
    scaler = StandardScaler() if scaler_type == 'standard' else MinMaxScaler()
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', scaler)
    ])
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    return ColumnTransformer([
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols)
    ])


# Define Pipeline
pipeline = Pipeline(
    [
        ('Preprocessor', build_preprocessor('standard')),
        ('Model', Ridge())
    ]
)


def cv_rmse(n_splits=5):
    """Cross-validated RMSE on the training set (lower is better)."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(
        pipeline, X_train, y_train,
        scoring='neg_root_mean_squared_error', cv=kf
    )
    return -scores.mean()


# Ridge (linear baseline) Objective
def objective_ridge(trial):
    scaler_type = trial.suggest_categorical('scaler_type', ['standard', 'minmax'])
    pipeline.set_params(Preprocessor=build_preprocessor(scaler_type))
    pipeline.set_params(
        Model=Ridge(
            alpha=trial.suggest_float('alpha', 1e-3, 1e3, log=True),
            solver=trial.suggest_categorical('solver', ['auto', 'svd', 'cholesky', 'lsqr'])
        )
    )
    return cv_rmse()


# KNN Objective
def objective_knn(trial):
    scaler_type = trial.suggest_categorical('scaler_type', ['standard', 'minmax'])
    pipeline.set_params(Preprocessor=build_preprocessor(scaler_type))
    pipeline.set_params(
        Model=KNeighborsRegressor(
            n_neighbors=trial.suggest_int('n_neighbors', 3, 31, step=2),
            weights=trial.suggest_categorical('weights', ['uniform', 'distance']),
            p=trial.suggest_int('p', 1, 3)
        )
    )
    return cv_rmse()


# Decision Tree Objective
def objective_dt(trial):
    scaler_type = trial.suggest_categorical('scaler_type', ['standard', 'minmax'])
    pipeline.set_params(Preprocessor=build_preprocessor(scaler_type))
    pipeline.set_params(
        Model=DecisionTreeRegressor(
            criterion=trial.suggest_categorical(
                'criterion', ['squared_error', 'friedman_mse', 'absolute_error']
            ),
            max_depth=trial.suggest_int('max_depth', 2, 30),
            min_samples_split=trial.suggest_int('min_samples_split', 2, 20),
            min_samples_leaf=trial.suggest_int('min_samples_leaf', 1, 20),
            max_features=trial.suggest_categorical('max_features', [None, 'sqrt', 'log2']),
            random_state=RANDOM_STATE
        )
    )
    return cv_rmse()


# SVR Objective
def objective_svr(trial):
    scaler_type = trial.suggest_categorical('scaler_type', ['standard', 'minmax'])
    pipeline.set_params(Preprocessor=build_preprocessor(scaler_type))

    # Kernel first (controls valid params)
    kernel = trial.suggest_categorical('kernel', ['linear', 'rbf', 'poly'])

    params = {
        'C': trial.suggest_float('C', 1e-2, 1e2, log=True),
        'epsilon': trial.suggest_float('epsilon', 1e-2, 1.0, log=True),
        'kernel': kernel
    }

    # Kernel-specific hyperparameters
    if kernel in ['rbf', 'poly']:
        params['gamma'] = trial.suggest_float('gamma', 1e-4, 1e-1, log=True)

    if kernel == 'poly':
        params['degree'] = trial.suggest_int('degree', 2, 4)

    pipeline.set_params(Model=SVR(**params))
    return cv_rmse(n_splits=3)  # SVR is slow on 12k rows, so fewer folds


# Random Forest Objective
def objective_rf(trial):
    scaler_type = trial.suggest_categorical('scaler_type', ['standard', 'minmax'])
    pipeline.set_params(Preprocessor=build_preprocessor(scaler_type))
    pipeline.set_params(
        Model=RandomForestRegressor(
            n_estimators=trial.suggest_int('n_estimators', 100, 400, step=50),
            criterion=trial.suggest_categorical('criterion', ['squared_error', 'friedman_mse']),
            max_depth=trial.suggest_int('max_depth', 5, 30),
            min_samples_split=trial.suggest_int('min_samples_split', 2, 20),
            min_samples_leaf=trial.suggest_int('min_samples_leaf', 1, 20),
            max_features=trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
            bootstrap=trial.suggest_categorical('bootstrap', [True, False]),
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    )
    return cv_rmse()


# Gradient Boosting Objective
def objective_gb(trial):
    scaler_type = trial.suggest_categorical('scaler_type', ['standard', 'minmax'])
    pipeline.set_params(Preprocessor=build_preprocessor(scaler_type))
    pipeline.set_params(
        Model=GradientBoostingRegressor(
            n_estimators=trial.suggest_int('n_estimators', 100, 400, step=50),
            learning_rate=trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            max_depth=trial.suggest_int('max_depth', 2, 8),
            min_samples_split=trial.suggest_int('min_samples_split', 2, 20),
            min_samples_leaf=trial.suggest_int('min_samples_leaf', 1, 20),
            max_features=trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
            subsample=trial.suggest_float('subsample', 0.5, 1.0),
            random_state=RANDOM_STATE
        )
    )
    return cv_rmse()


# Map model names to objective functions
objectives = {
    "Ridge": objective_ridge,
    "KNN": objective_knn,
    "DecisionTree": objective_dt,
    "SVR": objective_svr,
    "RandomForest": objective_rf,
    "GradientBoosting": objective_gb
}

# Set experiment
mlflow.set_experiment("MENTAL_TIREDNESS_PL_RUNS")

results = {}
model_dict = {model: i for i, model in enumerate(objectives.keys())}
scaler_dict = {'standard': 0, 'minmax': 1}

# Loop through each algorithm
for model_name, obj_fn in objectives.items():
    print(f"\n--- Optimizing {model_name} ---")

    mlflow_cb = MLflowCallback(
        tracking_uri=None,              # Auto-detect (str/None)
        metric_name="cv_rmse",          # Primary metric (str)
        mlflow_kwargs={                 # **MLflow start_run() kwargs**
            "nested": True              # Child runs under parent
        }
    )

    # Create Optuna study (we minimise RMSE)
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
    )

    # Parent run for this algorithm; each Optuna trial becomes a child run
    with mlflow.start_run(run_name=model_name):
        start_hpt = time.time()
        n_trials = 10 if model_name == "SVR" else 20
        study.optimize(obj_fn, n_trials=n_trials, callbacks=[mlflow_cb])
        hpt_time = time.time() - start_hpt

        print(f"Best CV RMSE for {model_name}: {study.best_value:.4f}")
        best_params = study.best_params
        results[model_name] = {"best_params": best_params, "best_cv_rmse": study.best_value}

        # Rebuild the pipeline with the best parameters
        pipeline.set_params(Preprocessor=build_preprocessor(best_params["scaler_type"]))

        if model_name == "Ridge":
            pipeline.set_params(Model=Ridge(
                alpha=best_params["alpha"],
                solver=best_params["solver"]
            ))
        elif model_name == "KNN":
            pipeline.set_params(Model=KNeighborsRegressor(
                n_neighbors=best_params["n_neighbors"],
                weights=best_params["weights"],
                p=best_params["p"]
            ))
        elif model_name == "DecisionTree":
            pipeline.set_params(Model=DecisionTreeRegressor(
                criterion=best_params["criterion"],
                max_depth=best_params["max_depth"],
                min_samples_split=best_params["min_samples_split"],
                min_samples_leaf=best_params["min_samples_leaf"],
                max_features=best_params["max_features"],
                random_state=RANDOM_STATE
            ))
        elif model_name == "SVR":
            params = {
                "kernel": best_params["kernel"],
                "C": best_params["C"],
                "epsilon": best_params["epsilon"]
            }
            if best_params["kernel"] in ["rbf", "poly"]:
                params["gamma"] = best_params["gamma"]
            if best_params["kernel"] == "poly":
                params["degree"] = best_params["degree"]
            pipeline.set_params(Model=SVR(**params))
        elif model_name == "RandomForest":
            pipeline.set_params(Model=RandomForestRegressor(
                n_estimators=best_params["n_estimators"],
                criterion=best_params["criterion"],
                max_depth=best_params["max_depth"],
                min_samples_split=best_params["min_samples_split"],
                min_samples_leaf=best_params["min_samples_leaf"],
                max_features=best_params["max_features"],
                bootstrap=best_params["bootstrap"],
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        elif model_name == "GradientBoosting":
            pipeline.set_params(Model=GradientBoostingRegressor(
                n_estimators=best_params["n_estimators"],
                learning_rate=best_params["learning_rate"],
                max_depth=best_params["max_depth"],
                min_samples_split=best_params["min_samples_split"],
                min_samples_leaf=best_params["min_samples_leaf"],
                max_features=best_params["max_features"],
                subsample=best_params["subsample"],
                random_state=RANDOM_STATE
            ))

        # Train the final model (timed separately from the tuning)
        start_fit = time.time()
        pipeline.fit(X_train, y_train)
        fit_time = time.time() - start_fit

        # Evaluate on test data
        start_test = time.time()
        y_pred = pipeline.predict(X_test)
        test_time = time.time() - start_test

        y_train_pred = pipeline.predict(X_train)

        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        train_mae = mean_absolute_error(y_train, y_train_pred)
        train_r2 = r2_score(y_train, y_train_pred)

        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        test_mae = mean_absolute_error(y_test, y_pred)
        test_r2 = r2_score(y_test, y_pred)

        print(f"{model_name} Train RMSE: {train_rmse:.4f}, Test RMSE: {test_rmse:.4f}")
        print(f"{model_name} Train R2: {train_r2:.4f}, Test R2: {test_r2:.4f}, Test MAE: {test_mae:.4f}")
        print(f"{model_name} HPT Time: {hpt_time:.2f}s, Fit Time: {fit_time:.2f}s, Test Time: {test_time:.2f}s")

        # Save model manually to track model size
        model_path = f"{model_name}_final_model.pkl"
        joblib.dump(pipeline, model_path)
        model_size = os.path.getsize(model_path)

        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metric("model_id", model_dict[model_name])
        mlflow.log_metric("Scaler_id", scaler_dict[best_params["scaler_type"]])
        mlflow.log_metric("best_cv_rmse", study.best_value)
        mlflow.log_metric("train_rmse", train_rmse)
        mlflow.log_metric("test_rmse", test_rmse)
        mlflow.log_metric("train_mae", train_mae)
        mlflow.log_metric("test_mae", test_mae)
        mlflow.log_metric("train_r2", train_r2)
        mlflow.log_metric("test_r2", test_r2)
        mlflow.log_metric("hpt_time", hpt_time)
        mlflow.log_metric("train_time", fit_time)
        mlflow.log_metric("test_time", test_time)
        mlflow.log_metric("model_size", model_size)
        mlflow.sklearn.log_model(
            pipeline,
            name=f"{model_name}_mental_tiredness_model",
            serialization_format="cloudpickle")  # , registered_model_name=f"MentalTiredness_{model_name}_Best")
        os.remove(model_path)

    results[model_name].update({
        "train_rmse": train_rmse,
        "test_rmse": test_rmse,
        "train_mae": train_mae,
        "test_mae": test_mae,
        "train_r2": train_r2,
        "test_r2": test_r2,
        "hpt_time": hpt_time,
        "fit_time": fit_time,
        "test_time": test_time,
        "model_size_bytes": model_size
    })

# Summary
print("\n--- Summary ---")
for model_name, res in results.items():
    print(f"{model_name}: CV RMSE={res['best_cv_rmse']:.4f}, Train RMSE={res['train_rmse']:.4f}, "
          f"Test RMSE={res['test_rmse']:.4f}, Test MAE={res['test_mae']:.4f}, Test R2={res['test_r2']:.4f}, "
          f"HPT Time={res['hpt_time']:.2f}s, Model Size={res['model_size_bytes']} bytes")

best_name = min(results, key=lambda k: results[k]["test_rmse"])
print(f"\nBest model on test set: {best_name} (RMSE={results[best_name]['test_rmse']:.4f})")
