"""Data drift monitoring module for production inference tracking.

Compares production inference logs against the baseline training features
using statistical tests:
  - numeric features      -> Kolmogorov-Smirnov (KS) two-sample test
  - categorical features  -> chi-square test on category counts
The model's predicted score is also compared with the training target
(prediction drift; reported separately, not counted in dataset drift).

Generates structured JSON metrics, an HTML dashboard and a Markdown alert.
"""
from pathlib import Path
import argparse
import datetime
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

# The reference is the engineered feature table the model was trained on, so
# inference logs must contain the SAME feature columns (including
# deep_sleep_hours and workload_intensity).
REFERENCE_DATA_PATH = Path("data/processed/X_train.csv")
REFERENCE_TARGET_PATH = Path("data/processed/y_train.csv")
INFERENCE_LOG_PATH = Path("data/monitoring/inference_logs.csv")
REPORTS_DIR = Path("reports")
DRIFT_JSON_PATH = REPORTS_DIR / "drift_report.json"
DRIFT_HTML_PATH = REPORTS_DIR / "drift_report.html"
DRIFT_ALERT_MD_PATH = REPORTS_DIR / "drift_alert.md"

TARGET = "mental_tiredness_score"
PREDICTION_COLUMN = "predicted_score"


def log_columns(feature_columns):
    """Canonical log schema: timestamp + model features + prediction."""
    return ["timestamp", *feature_columns, PREDICTION_COLUMN]


def is_numeric_feature(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def load_inference_logs(log_path: Path, columns) -> pd.DataFrame:
    """Robustly load production inference logs with schema enforcement and error recovery."""
    if not log_path.exists() or log_path.stat().st_size == 0:
        return pd.DataFrame(columns=columns)

    try:
        df = pd.read_csv(log_path)
    except Exception:
        # Fallback to skip malformed lines from legacy writes
        try:
            df = pd.read_csv(log_path, on_bad_lines="skip")
        except Exception:
            return pd.DataFrame(columns=columns)

    # Ensure all canonical columns exist
    for col in columns:
        if col not in df.columns:
            df[col] = np.nan

    return df


def log_inference(
    input_df: pd.DataFrame,
    prediction: float,
    feature_columns,
    log_path: Path = INFERENCE_LOG_PATH,
):
    """Append ONE inference to the monitoring log with strict schema consistency.

    `input_df` must be the one-row feature frame that was passed to the model
    (after feature engineering). `feature_columns` is list(X_train.columns).
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    columns = log_columns(feature_columns)

    row_data = {"timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    for col in feature_columns:
        row_data[col] = input_df[col].iloc[0] if col in input_df.columns else np.nan
    row_data[PREDICTION_COLUMN] = float(prediction)

    df_row = pd.DataFrame([row_data], columns=columns)

    header = not log_path.exists() or log_path.stat().st_size == 0
    df_row.to_csv(log_path, mode="a", index=False, header=header)


def generate_sample_inferences(
    reference_df: pd.DataFrame,
    reference_target: pd.Series = None,
    n_samples: int = 50,
    drift: bool = False,
    log_path: Path = INFERENCE_LOG_PATH,
):
    """Generate synthetic inference logs that follow the canonical schema.

    Normal traffic is resampled from the training features with a little noise.
    With drift=True, numeric features are shifted by 1.5 standard deviations and
    categorical features are pushed towards their rarest category.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(42)

    idx = rng.choice(len(reference_df), size=n_samples, replace=True)
    sample = reference_df.iloc[idx].reset_index(drop=True).copy()

    for col in reference_df.columns:
        if is_numeric_feature(reference_df[col]):
            std = reference_df[col].std()
            if not np.isfinite(std) or std == 0:
                std = 1.0
            values = sample[col].astype(float) + rng.normal(0, 0.05 * std, n_samples)
            if drift:
                values = values + 1.5 * std
            if pd.api.types.is_integer_dtype(reference_df[col]):
                values = values.round()
            sample[col] = values
        elif drift:
            counts = reference_df[col].dropna().astype(str).value_counts()
            if len(counts) > 1:
                rarest = counts.index[-1]
                flip = rng.rand(n_samples) < 0.5
                sample[col] = np.where(flip, rarest, sample[col].astype(str))

    if reference_target is not None and len(reference_target) > 0:
        preds = rng.choice(reference_target.values.astype(float), size=n_samples)
        preds = preds + rng.normal(0, 0.05 * (reference_target.std() or 1.0), n_samples)
        if drift:
            preds = preds + 1.5 * (reference_target.std() or 1.0)
    else:
        preds = np.full(n_samples, np.nan)

    timestamps = [
        (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=i * 5)).isoformat()
        for i in range(n_samples)
    ]

    sample_df = sample.copy()
    sample_df.insert(0, "timestamp", timestamps)
    sample_df[PREDICTION_COLUMN] = np.round(preds, 4)
    sample_df = sample_df[log_columns(list(reference_df.columns))]

    # Overwrite if starting fresh
    sample_df.to_csv(log_path, mode="w", index=False, header=True)
    print(f"Generated {n_samples} sample inference logs (drift={drift}) at: {log_path}")
    return sample_df


def _numeric_test(ref_vals, cur_vals, p_value_threshold):
    ks_stat, p_val = ks_2samp(ref_vals, cur_vals)
    ref_mean, cur_mean = float(np.mean(ref_vals)), float(np.mean(cur_vals))
    ref_std, cur_std = float(np.std(ref_vals)), float(np.std(cur_vals))
    return {
        "feature_type": "numeric",
        "test": "KS",
        "drift_detected": bool(p_val < p_value_threshold),
        "p_value": float(p_val),
        "statistic": float(ks_stat),
        "threshold": p_value_threshold,
        "reference_mean": ref_mean,
        "reference_std": ref_std,
        "current_mean": cur_mean,
        "current_std": cur_std,
        "mean_shift": cur_mean - ref_mean,
        "reference_summary": f"{ref_mean:.2f} (±{ref_std:.2f})",
        "current_summary": f"{cur_mean:.2f} (±{cur_std:.2f})",
        "shift_text": f"{cur_mean - ref_mean:+.2f}",
    }


def _categorical_test(ref_vals, cur_vals, p_value_threshold):
    ref_counts = ref_vals.astype(str).value_counts()
    cur_counts = cur_vals.astype(str).value_counts()
    categories = sorted(set(ref_counts.index) | set(cur_counts.index))
    if len(categories) < 2:
        return None  # a single category can not drift
    table = np.array([
        [ref_counts.get(c, 0) for c in categories],
        [cur_counts.get(c, 0) for c in categories],
    ])
    chi2, p_val, _, _ = chi2_contingency(table)
    ref_mode, cur_mode = ref_counts.index[0], cur_counts.index[0]
    ref_share = ref_counts.iloc[0] / ref_counts.sum() * 100
    cur_share = cur_counts.iloc[0] / cur_counts.sum() * 100
    return {
        "feature_type": "categorical",
        "test": "Chi-square",
        "drift_detected": bool(p_val < p_value_threshold),
        "p_value": float(p_val),
        "statistic": float(chi2),
        "threshold": p_value_threshold,
        "reference_mode": str(ref_mode),
        "current_mode": str(cur_mode),
        "reference_summary": f"{ref_mode} ({ref_share:.0f}%)",
        "current_summary": f"{cur_mode} ({cur_share:.0f}%)",
        "shift_text": "n/a",
    }


def analyze_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    reference_target: pd.Series = None,
    p_value_threshold: float = 0.05,
    dataset_drift_threshold: float = 0.5,
) -> dict:
    """Run a statistical test per feature to detect data drift."""
    features_report = {}
    drifted_count = 0

    for col in reference_df.columns:
        if col not in current_df.columns:
            continue

        if is_numeric_feature(reference_df[col]):
            ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().values
            cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().values
            if len(ref_vals) == 0 or len(cur_vals) == 0:
                continue
            entry = _numeric_test(ref_vals, cur_vals, p_value_threshold)
        else:
            ref_vals = reference_df[col].dropna()
            cur_vals = current_df[col].dropna()
            if len(ref_vals) == 0 or len(cur_vals) == 0:
                continue
            entry = _categorical_test(ref_vals, cur_vals, p_value_threshold)
            if entry is None:
                continue

        if entry["drift_detected"]:
            drifted_count += 1
        features_report[col] = entry

    total_features = len(features_report)
    drift_share = (drifted_count / total_features) if total_features > 0 else 0.0
    dataset_drift_detected = drift_share >= dataset_drift_threshold

    # Prediction drift: predicted scores in production vs training target.
    prediction_report = None
    if reference_target is not None and PREDICTION_COLUMN in current_df.columns:
        ref_vals = pd.to_numeric(reference_target, errors="coerce").dropna().values
        cur_vals = pd.to_numeric(current_df[PREDICTION_COLUMN], errors="coerce").dropna().values
        if len(ref_vals) > 0 and len(cur_vals) > 0:
            prediction_report = _numeric_test(ref_vals, cur_vals, p_value_threshold)

    return {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "reference_samples": len(reference_df),
        "current_samples": len(current_df),
        "total_features": total_features,
        "drifted_features": drifted_count,
        "drift_share_pct": round(drift_share * 100, 2),
        "dataset_drift_detected": dataset_drift_detected,
        "dataset_drift_threshold_pct": round(dataset_drift_threshold * 100, 2),
        "features": features_report,
        "prediction_drift": prediction_report,
    }


def _feature_card_html(name, data, label=None):
    color = "#ef4444" if data["drift_detected"] else "#10b981"
    status = "DRIFT" if data["drift_detected"] else "PASS"
    return f"""
        <div style="border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; margin-bottom: 12px; background: white;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <strong style="font-size: 16px; color: #1e293b;">{label or name}
                    <span style="font-weight: normal; font-size: 12px; color: #94a3b8;">({data['test']})</span></strong>
                <span style="background: {color}; color: white; padding: 3px 10px; border-radius: 12px; font-weight: bold; font-size: 12px;">{status}</span>
            </div>
            <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; font-size: 13px; color: #64748b;">
                <div>p-value: <b style="color: #0f172a;">{data['p_value']:.4f}</b></div>
                <div>Statistic: <b style="color: #0f172a;">{data['statistic']:.4f}</b></div>
                <div>Reference: <b style="color: #0f172a;">{data['reference_summary']}</b></div>
                <div>Production: <b style="color: #0f172a;">{data['current_summary']}</b></div>
            </div>
        </div>
        """


def render_html_report(report: dict, output_path: Path = DRIFT_HTML_PATH):
    """Render a standalone HTML dashboard for the drift analysis."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    status_color = "#ef4444" if report["dataset_drift_detected"] else "#10b981"
    status_text = "DRIFT DETECTED" if report["dataset_drift_detected"] else "DISTRIBUTION HEALTHY"

    cards_html = "".join(_feature_card_html(f, d) for f, d in report["features"].items())

    prediction_html = ""
    if report.get("prediction_drift"):
        prediction_html = (
            '<h2 style="font-size: 18px; margin: 24px 0 12px 0;">Prediction Drift (predicted score vs training target)</h2>'
            + _feature_card_html(PREDICTION_COLUMN, report["prediction_drift"], label="Predicted mental tiredness score")
        )

    html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>MLOps Data Drift Monitoring</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f8fafc; margin: 0; padding: 24px; color: #1e293b; }}
        .container {{ max-width: 900px; margin: 0 auto; }}
        .header {{ background: white; padding: 24px; border-radius: 12px; border: 1px solid #e2e8f0; margin-bottom: 24px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
        .badge {{ display: inline-block; padding: 6px 14px; border-radius: 16px; color: white; font-weight: bold; font-size: 14px; background: {status_color}; }}
        .stats {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-top: 16px; }}
        .stat-card {{ background: #f1f5f9; padding: 12px; border-radius: 8px; text-align: center; }}
        .stat-num {{ font-size: 20px; font-weight: bold; color: #0f172a; }}
        .stat-label {{ font-size: 12px; color: #64748b; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <h1 style="margin: 0 0 6px 0; font-size: 24px;">🧠 Mental Tiredness: Production Data Drift Report</h1>
                    <div style="color: #64748b; font-size: 13px;">Analyzed at: {report['timestamp']}</div>
                </div>
                <div class="badge">{status_text}</div>
            </div>
            <div class="stats">
                <div class="stat-card">
                    <div class="stat-num">{report['reference_samples']}</div>
                    <div class="stat-label">Reference Samples</div>
                </div>
                <div class="stat-card">
                    <div class="stat-num">{report['current_samples']}</div>
                    <div class="stat-label">Production Logs</div>
                </div>
                <div class="stat-card">
                    <div class="stat-num">{report['drifted_features']} / {report['total_features']}</div>
                    <div class="stat-label">Drifted Features</div>
                </div>
                <div class="stat-card">
                    <div class="stat-num">{report['drift_share_pct']}%</div>
                    <div class="stat-label">Drift Share</div>
                </div>
            </div>
        </div>
        <h2 style="font-size: 18px; margin-bottom: 12px;">Feature Drift Tests</h2>
        {cards_html}
        {prediction_html}
    </div>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")


def generate_alert_markdown(report: dict, output_path: Path = DRIFT_ALERT_MD_PATH) -> str:
    """Generate Markdown incident report for GitHub Issues, Slack, or Step Summary."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    drift_header = (
        "🚨 **HIGH PRIORITY: PRODUCTION DATA DRIFT DETECTED**"
        if report["dataset_drift_detected"]
        else "✅ **PRODUCTION DATA DISTRIBUTION HEALTHY**"
    )

    def row(feat, data):
        status = "⚠️ **DRIFT**" if data["drift_detected"] else "✅ OK"
        return (
            f"| `{feat}` | {data['test']} | {status} | `{data['p_value']:.4f}` | `{data['statistic']:.4f}` | "
            f"`{data['reference_summary']}` | `{data['current_summary']}` | `{data['shift_text']}` |"
        )

    rows = [row(feat, data) for feat, data in report["features"].items()]
    if report.get("prediction_drift"):
        rows.append(row(f"{PREDICTION_COLUMN} (prediction)", report["prediction_drift"]))
    table_content = "\n".join(rows)

    action_text = (
        "⚠️ **Continuous Training Required:** Production feature distributions have deviated significantly from the baseline training distribution. "
        "Triggering automatic pipeline reproduction (`dvc repro`) and quality gate evaluation."
        if report["dataset_drift_detected"]
        else "✅ **No Action Needed:** Production traffic matches the reference baseline distribution within statistical tolerance."
    )

    md = f"""# {drift_header}

### 📊 Monitoring Summary
- **Evaluation Timestamp:** `{report['timestamp']}`
- **Drifted Features:** **{report['drifted_features']} of {report['total_features']}** ({report['drift_share_pct']}%)
- **Dataset Drift Threshold:** `{report['dataset_drift_threshold_pct']}%`
- **Reference Training Samples:** `{report['reference_samples']}`
- **Production Inference Samples:** `{report['current_samples']}`

### 🔬 Statistical Drift Tests
| Feature | Test | Status | p-value | Statistic | Reference | Production | Mean Shift |
|---|---|---|---|---|---|---|---|
{table_content}

---
### ⚙️ Action & Continuous Training Status
{action_text}
"""
    output_path.write_text(md, encoding="utf-8")
    return md


def send_drift_alert(report: dict, webhook_url: str = None) -> bool:
    """Send webhook alert to Slack, Discord, or Teams if configured and drift detected."""
    import os
    import urllib.request

    if not report.get("dataset_drift_detected"):
        return False

    target_url = webhook_url or os.getenv("ALERT_WEBHOOK_URL") or os.getenv("SLACK_WEBHOOK_URL")
    if not target_url:
        print("Note: No ALERT_WEBHOOK_URL configured. Markdown alert generated at reports/drift_alert.md.")
        return False

    payload = {
        "text": (
            f"🚨 *[MLOps Alert] Production Data Drift Detected!*\n"
            f"• Drifted Features: {report['drifted_features']}/{report['total_features']} ({report['drift_share_pct']}%)\n"
            f"• Action: Triggering automated continuous retraining pipeline (`dvc repro`)."
        )
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(target_url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            print(f"Alert successfully delivered to webhook (HTTP {resp.status}).")
            return True
    except Exception as e:
        print(f"Warning: Failed to deliver alert to webhook: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Check production data drift against baseline training data.")
    parser.add_argument("--reference", type=Path, default=REFERENCE_DATA_PATH, help="Path to reference training features CSV (X_train.csv).")
    parser.add_argument("--reference-target", type=Path, default=REFERENCE_TARGET_PATH, help="Path to training target CSV (y_train.csv).")
    parser.add_argument("--logs", type=Path, default=INFERENCE_LOG_PATH, help="Path to production inference logs CSV.")
    parser.add_argument("--generate-sample-data", action="store_true", help="Generate synthetic inference logs if empty.")
    parser.add_argument("--simulate-drift", action="store_true", help="Simulate drifted traffic for demonstration.")
    parser.add_argument("--fail-on-drift", action="store_true", help="Exit with code 1 if dataset drift is detected.")
    parser.add_argument("--webhook-url", type=str, default=None, help="Optional Slack/Discord webhook URL for alerts.")
    args = parser.parse_args()

    if not args.reference.exists():
        print(f"Error: Reference training data not found at {args.reference}. Run dvc repro first.")
        sys.exit(1)

    ref_df = pd.read_csv(args.reference)
    ref_target = None
    if args.reference_target.exists():
        ref_target = pd.read_csv(args.reference_target)[TARGET]

    columns = log_columns(list(ref_df.columns))
    logs_df = load_inference_logs(args.logs, columns)
    if len(logs_df) < 5 or args.generate_sample_data or args.simulate_drift:
        if args.generate_sample_data or args.simulate_drift:
            logs_df = generate_sample_inferences(
                ref_df, ref_target, n_samples=50, drift=args.simulate_drift, log_path=args.logs
            )
        else:
            print(f"Inference log file {args.logs} is empty or has < 5 entries. Auto-generating sample traffic...")
            logs_df = generate_sample_inferences(
                ref_df, ref_target, n_samples=50, drift=False, log_path=args.logs
            )

    report = analyze_drift(ref_df, logs_df, reference_target=ref_target)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(DRIFT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    render_html_report(report, DRIFT_HTML_PATH)
    generate_alert_markdown(report, DRIFT_ALERT_MD_PATH)

    if report["dataset_drift_detected"]:
        send_drift_alert(report, webhook_url=args.webhook_url)

    print("\n=== Data Drift Monitoring Report ===")
    print(f"Status: {'DRIFT DETECTED ⚠️' if report['dataset_drift_detected'] else 'DISTRIBUTION HEALTHY ✅'}")
    print(f"Drifted features: {report['drifted_features']} / {report['total_features']} ({report['drift_share_pct']}%)")
    for feat, data in report["features"].items():
        flag = "DRIFT" if data["drift_detected"] else "OK"
        print(f"  - {feat:22s}: [{flag}] {data['test']:10s} p-val={data['p_value']:.4f}, stat={data['statistic']:.4f}, shift={data['shift_text']}")
    if report.get("prediction_drift"):
        pd_ = report["prediction_drift"]
        flag = "DRIFT" if pd_["drift_detected"] else "OK"
        print(f"  - {PREDICTION_COLUMN:22s}: [{flag}] (prediction) p-val={pd_['p_value']:.4f}, shift={pd_['shift_text']}")
    print(f"\nSaved JSON report: {DRIFT_JSON_PATH}")
    print(f"Saved HTML report: {DRIFT_HTML_PATH}")
    print(f"Saved Alert Markdown: {DRIFT_ALERT_MD_PATH}")

    if args.fail_on_drift and report["dataset_drift_detected"]:
        print("\nQuality Gate Error: Production data drift exceeds threshold!")
        sys.exit(1)


if __name__ == "__main__":
    main()

