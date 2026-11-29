from pathlib import Path
import glob
import pandas as pd
import pytest

RAW_DIR = Path("data/raw")
TRAIN_DATA_PATH = Path("data/processed/train.csv")
TEST_DATA_PATH = Path("data/processed/test.csv")

TARGET = "mental_tiredness_score"
# Columns we know from the HPT file (after cleaning: lower case, underscores)
RAW_REQUIRED = ["sleep_hours", "deep_sleep_pct", "workload_score", "context_switch_count", TARGET]
ENGINEERED = ["deep_sleep_hours", "workload_intensity"]


def _load_raw():
    files = glob.glob(str(RAW_DIR / "mental_tiredness_score_prediction_dataset*"))
    assert files, f"Raw dataset not found in {RAW_DIR}"
    df = pd.read_csv(files[0])
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df


def test_raw_dataset_exists_and_valid():
    """Raw dataset exists, has the required columns and a numeric, non-null target."""
    df = _load_raw()
    assert len(df) > 0, "Raw dataset is empty"
    for col in RAW_REQUIRED:
        assert col in df.columns, f"Missing column {col} in raw data"
    assert pd.api.types.is_numeric_dtype(df[TARGET]), "Target must be numeric (regression)"
    assert df[TARGET].isnull().sum() == 0, "Null values found in target"


def test_preprocessed_splits_exist_and_consistent():
    """Train/test files exist, have no duplicates, and match the deduplicated raw data."""
    assert TRAIN_DATA_PATH.exists(), f"Train set not found at {TRAIN_DATA_PATH}"
    assert TEST_DATA_PATH.exists(), f"Test set not found at {TEST_DATA_PATH}"

    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)
    raw_dedup = _load_raw().drop_duplicates()

    assert len(train_df) + len(test_df) == len(raw_dedup), (
        "Train + test rows must equal the deduplicated raw rows"
    )

    # 80/20 split (test_size=0.2), small tolerance
    test_share = len(test_df) / (len(train_df) + len(test_df))
    assert abs(test_share - 0.2) < 0.01, f"Expected ~20% test split, got {test_share:.2%}"

    # Same columns in both splits, and the target is present
    assert list(train_df.columns) == list(test_df.columns)
    assert TARGET in train_df.columns


def test_engineered_features_present_and_correct():
    """Sprint 3 features are created correctly (if feature engineering is applied to the splits)."""
    train_df = pd.read_csv(TRAIN_DATA_PATH)
    if not all(c in train_df.columns for c in ENGINEERED):
        pytest.skip("Engineered features are created inside the model stage, not in processed data")

    expected_deep = train_df["sleep_hours"] * (train_df["deep_sleep_pct"] / 100.0)
    expected_work = train_df["workload_score"] * train_df["context_switch_count"]
    assert (train_df["deep_sleep_hours"] - expected_deep).abs().max() < 1e-6
    assert (train_df["workload_intensity"] - expected_work).abs().max() < 1e-6