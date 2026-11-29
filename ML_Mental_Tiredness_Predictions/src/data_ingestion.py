from pathlib import Path
import glob

import pandas as pd

RAW_DIR = Path("data/raw")
RAW_PATTERN = "mental_tiredness_score_prediction_dataset*"
OUTPUT_PATH = Path("data/ingested/mental_tiredness.csv")

TARGET = "mental_tiredness_score"

# Columns that the feature-engineering step needs, plus the target.
# Any other columns (numeric or categorical) are kept as they are.
REQUIRED_COLUMNS = [
    TARGET,
    "sleep_hours",
    "deep_sleep_pct",
    "workload_score",
    "context_switch_count",
]


def find_raw_file():
    """Find the CSV in data/raw, whatever the exact ending of the name is."""
    matches = sorted(glob.glob(str(RAW_DIR / RAW_PATTERN)))
    if not matches:
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DIR}/{RAW_PATTERN}. "
            "Put the mental tiredness CSV in data/raw/."
        )
    return Path(matches[0])


def main():
    raw_path = find_raw_file()
    print(f"Using: {raw_path}")

    data = pd.read_csv(raw_path)

    # Same column cleaning as in the HPT scripts.
    data.columns = (
        data.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)
    )

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if data.empty:
        raise ValueError("The input dataset is empty.")

    # A regression row without a target cannot be used for training or testing.
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    before = len(data)
    data = data.dropna(subset=[TARGET]).reset_index(drop=True)
    print(f"Dropped {before - len(data)} rows with a missing/invalid target.")

    if data.empty:
        raise ValueError("No rows left after removing missing targets.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_PATH, index=False)

    print(f"Data ingestion completed: {data.shape[0]} rows, {data.shape[1]} columns")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
