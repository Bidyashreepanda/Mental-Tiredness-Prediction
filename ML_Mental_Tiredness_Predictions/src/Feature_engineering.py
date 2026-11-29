from pathlib import Path

import pandas as pd

TRAIN_INPUT = Path("data/processed/train.csv")
TEST_INPUT = Path("data/processed/test.csv")

X_TRAIN_PATH = Path("data/processed/X_train.csv")
X_TEST_PATH = Path("data/processed/X_test.csv")
Y_TRAIN_PATH = Path("data/processed/y_train.csv")
Y_TEST_PATH = Path("data/processed/y_test.csv")

TARGET = "mental_tiredness_score"

SOURCE_COLUMNS = [
    "sleep_hours",
    "deep_sleep_pct",
    "workload_score",
    "context_switch_count",
]


def add_engineered_features(data):
    """The two features from the HPT scripts (Sprint 3).

    Both are row-wise formulas, so they use no statistics from other rows
    and cannot leak information between train and test.
    """
    data = data.copy()
    for col in SOURCE_COLUMNS:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data["deep_sleep_hours"] = data["sleep_hours"] * (data["deep_sleep_pct"] / 100.0)
    data["workload_intensity"] = data["workload_score"] * data["context_switch_count"]
    return data


def transform_split(input_path):
    data = pd.read_csv(input_path)

    missing = sorted(set(SOURCE_COLUMNS + [TARGET]) - set(data.columns))
    if missing:
        raise ValueError(f"Missing columns in {input_path}: {missing}")

    data = add_engineered_features(data)

    # Imputation, scaling and one-hot encoding stay inside the sklearn
    # Pipeline (model_building.py) so cross-validation and train/test
    # do not leak information.
    X = data.drop(columns=[TARGET])
    y = data[TARGET]
    return X, y


def main():
    X_train, y_train = transform_split(TRAIN_INPUT)
    X_test, y_test = transform_split(TEST_INPUT)

    # The model needs exactly the same columns in the same order.
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Train and test feature columns do not match.")

    X_TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)

    X_train.to_csv(X_TRAIN_PATH, index=False)
    X_test.to_csv(X_TEST_PATH, index=False)
    y_train.to_frame(name=TARGET).to_csv(Y_TRAIN_PATH, index=False)
    y_test.to_frame(name=TARGET).to_csv(Y_TEST_PATH, index=False)

    print("Feature engineering and target separation completed.")
    print(f"Added features: deep_sleep_hours, workload_intensity")
    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(f"Saved split files under: {X_TRAIN_PATH.parent}")


if __name__ == "__main__":
    main()

