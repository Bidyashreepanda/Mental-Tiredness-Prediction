from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.monitor_drift import (
    PREDICTION_COLUMN,
    analyze_drift,
    generate_alert_markdown,
    generate_sample_inferences,
    load_inference_logs,
    log_columns,
    log_inference,
    send_drift_alert,
)

# Numeric model features (same names as the engineered training table)
FEATURE_COLUMNS = [
    "sleep_hours",
    "deep_sleep_pct",
    "workload_score",
    "context_switch_count",
    "deep_sleep_hours",
    "workload_intensity",
]


def _make_df(mean, std, n=150, seed=42):
    rng = np.random.RandomState(seed)
    return pd.DataFrame({col: rng.normal(mean, std, n) for col in FEATURE_COLUMNS})


def test_log_inference_writes_record(tmp_path):
    """Logging one inference appends a valid structured record."""
    test_log = tmp_path / "test_logs.csv"
    input_sample = _make_df(5.0, 1.0, n=1, seed=0)

    log_inference(input_sample, 63.5, FEATURE_COLUMNS, log_path=test_log)

    assert test_log.exists()
    logged_df = pd.read_csv(test_log)
    assert len(logged_df) == 1
    assert list(logged_df.columns) == log_columns(FEATURE_COLUMNS)
    assert logged_df.iloc[0][PREDICTION_COLUMN] == pytest.approx(63.5)


def test_log_inference_appends_without_duplicate_header(tmp_path):
    """A second inference is appended as a new row, with the header written once."""
    test_log = tmp_path / "test_logs.csv"
    sample = _make_df(5.0, 1.0, n=1, seed=1)

    log_inference(sample, 50.0, FEATURE_COLUMNS, log_path=test_log)
    log_inference(sample, 60.0, FEATURE_COLUMNS, log_path=test_log)

    logged_df = pd.read_csv(test_log)
    assert len(logged_df) == 2
    assert list(logged_df[PREDICTION_COLUMN]) == [50.0, 60.0]


def test_load_inference_logs_missing_file_returns_empty(tmp_path):
    """A missing log file gives an empty frame with the canonical columns."""
    cols = log_columns(FEATURE_COLUMNS)
    df = load_inference_logs(tmp_path / "does_not_exist.csv", cols)
    assert df.empty
    assert list(df.columns) == cols


def test_analyze_drift_no_drift_when_identical():
    """Identical distributions report no drift."""
    ref_df = _make_df(5.0, 1.0, n=100)
    report = analyze_drift(ref_df, ref_df.copy())

    assert report["dataset_drift_detected"] is False
    assert report["drifted_features"] == 0
    assert report["drift_share_pct"] == 0.0
    assert report["total_features"] == len(FEATURE_COLUMNS)


def test_analyze_drift_detects_distribution_shift():
    """A large shift is detected by the KS test on every numeric feature."""
    ref_df = _make_df(5.0, 0.5, seed=42)
    curr_df = _make_df(15.0, 0.5, seed=7)

    report = analyze_drift(ref_df, curr_df)
    assert report["dataset_drift_detected"] is True
    assert report["drifted_features"] == len(FEATURE_COLUMNS)
    assert all(f["test"] == "KS" for f in report["features"].values())


def test_analyze_drift_categorical_feature_uses_chi_square():
    """Categorical columns use the chi-square test and can drift."""
    ref_df = pd.DataFrame({"job_type": ["office"] * 90 + ["remote"] * 10})
    curr_df = pd.DataFrame({"job_type": ["office"] * 10 + ["remote"] * 90})

    report = analyze_drift(ref_df, curr_df)
    entry = report["features"]["job_type"]
    assert entry["feature_type"] == "categorical"
    assert entry["test"] == "Chi-square"
    assert entry["drift_detected"] is True


def test_prediction_drift_reported_separately():
    """Predicted scores are compared with the training target, outside dataset drift."""
    ref_df = _make_df(5.0, 1.0, n=100)
    curr_df = ref_df.copy()
    curr_df[PREDICTION_COLUMN] = np.random.RandomState(1).normal(90, 1, 100)
    ref_target = pd.Series(np.random.RandomState(2).normal(40, 1, 100))

    report = analyze_drift(ref_df, curr_df, reference_target=ref_target)
    assert report["prediction_drift"] is not None
    assert report["prediction_drift"]["drift_detected"] is True
    assert report["dataset_drift_detected"] is False  # features are identical


def test_generate_sample_inferences_follows_schema(tmp_path):
    """Synthetic logs use the canonical schema, and drift=True shifts the features."""
    ref_df = _make_df(5.0, 1.0, n=200)
    ref_target = pd.Series(np.random.RandomState(3).normal(50, 5, 200))
    log_path = tmp_path / "logs.csv"

    normal = generate_sample_inferences(ref_df, ref_target, n_samples=50, drift=False, log_path=log_path)
    assert list(normal.columns) == log_columns(list(ref_df.columns))
    assert len(normal) == 50

    drifted = generate_sample_inferences(ref_df, ref_target, n_samples=50, drift=True, log_path=log_path)
    assert drifted[FEATURE_COLUMNS[0]].mean() > normal[FEATURE_COLUMNS[0]].mean()


def test_generate_alert_markdown_creates_valid_report(tmp_path):
    """Alert markdown is written with the expected headers and test names."""
    alert_path = tmp_path / "test_alert.md"
    report = analyze_drift(_make_df(5.0, 0.5, n=100), _make_df(10.0, 0.5, n=100, seed=7))
    md_text = generate_alert_markdown(report, output_path=alert_path)

    assert alert_path.exists()
    assert "DATA DRIFT DETECTED" in md_text
    assert "Continuous Training Required" in md_text
    assert "KS" in md_text  # your report names the numeric test "KS"


def test_send_drift_alert_graceful_without_webhook(monkeypatch):
    """A missing webhook does not crash, even if env variables are empty."""
    monkeypatch.delenv("ALERT_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    report = {"dataset_drift_detected": True, "drifted_features": 4, "total_features": 4, "drift_share_pct": 100.0}
    assert send_drift_alert(report, webhook_url=None) is False


def test_send_drift_alert_returns_false_when_no_drift():
    """No drift means no alert is sent."""
    assert send_drift_alert({"dataset_drift_detected": False}, webhook_url="http://example.invalid") is False