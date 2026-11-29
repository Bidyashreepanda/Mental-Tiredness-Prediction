from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

MODEL_PATH = Path("models/model.pkl")
TRAIN_DATA_PATH = Path("data/processed/train.csv")
TEST_DATA_PATH = Path("data/processed/test.csv")
TARGET = "mental_tiredness_score"


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Same feature engineering as the training code (Sprint 3).

    The processed train/test CSV files keep the raw columns, but the model was
    trained with these two extra columns, so we add them before predict().
    """
    df = df.copy()
    if "deep_sleep_hours" not in df.columns:
        df["deep_sleep_hours"] = df["sleep_hours"] * (df["deep_sleep_pct"] / 100.0)
    if "workload_intensity" not in df.columns:
        df["workload_intensity"] = df["workload_score"] * df["context_switch_count"]
    return df


def _load_xy(path: Path):
    assert path.exists(), f"Data file not found at {path}"
    df = pd.read_csv(path)
    return add_engineered_features(df.drop(columns=[TARGET])), df[TARGET]


@pytest.fixture(scope="module")
def model():
    assert MODEL_PATH.exists(), f"Champion model not found at {MODEL_PATH}"
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def sample_rows():
    """Real rows from the training data, with the engineered features added."""
    X, y = _load_xy(TRAIN_DATA_PATH)
    return X.head(5), y.head(5)


def test_add_engineered_features_formula():
    """The helper creates the two Sprint 3 features correctly."""
    df = pd.DataFrame({
        "sleep_hours": [8.0], "deep_sleep_pct": [25.0],
        "workload_score": [4.0], "context_switch_count": [10],
    })
    out = add_engineered_features(df)
    assert out.loc[0, "deep_sleep_hours"] == pytest.approx(2.0)
    assert out.loc[0, "workload_intensity"] == pytest.approx(40.0)


def test_model_pipeline_structure(model):
    """Champion is a Pipeline with Preprocessor and Model stages (same names as the HPT file)."""
    assert hasattr(model, "steps"), "Model should be a scikit-learn Pipeline"
    step_names = [name for name, _ in model.steps]
    assert "Preprocessor" in step_names, "Pipeline missing 'Preprocessor' stage"
    assert "Model" in step_names, "Pipeline missing 'Model' stage"


def test_single_row_inference(model, sample_rows):
    """One row gives one finite numeric prediction."""
    X, _ = sample_rows
    pred = model.predict(X.iloc[[0]])
    assert len(pred) == 1
    assert np.isfinite(pred[0])


def test_batch_inference_shape_and_range(model, sample_rows):
    """Batch inference returns one finite value per row, near the real target range."""
    X, _ = sample_rows
    preds = model.predict(X)
    assert len(preds) == len(X)
    assert np.all(np.isfinite(preds))

    full_y = pd.read_csv(TRAIN_DATA_PATH)[TARGET]
    margin = 0.5 * (full_y.max() - full_y.min())
    assert preds.min() > full_y.min() - margin
    assert preds.max() < full_y.max() + margin


def test_prediction_determinism(model, sample_rows):
    """Same input always gives the same output."""
    X, _ = sample_rows
    row = X.iloc[[0]]
    assert model.predict(row)[0] == model.predict(row)[0]


def test_model_beats_mean_baseline(model):
    """Champion must be better than predicting the mean (R2 > 0 on the test set)."""
    from sklearn.metrics import r2_score
    X_test, y_test = _load_xy(TEST_DATA_PATH)
    assert r2_score(y_test, model.predict(X_test)) > 0.0