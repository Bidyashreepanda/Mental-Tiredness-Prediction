"""Streamlit serving application for the Mental Tiredness MLOps Pipeline.

Features:
- Live model inference (mental tiredness score) with personal tips.
- Production payload and prediction logging for data drift tracking.
- Model metadata and lineage inspector.
- Real-time data drift monitoring dashboard.
"""
from pathlib import Path
import json
import os

import joblib
import pandas as pd
import streamlit as st

from src.monitor_drift import (
    INFERENCE_LOG_PATH,
    REFERENCE_DATA_PATH,
    REFERENCE_TARGET_PATH,
    TARGET,
    analyze_drift,
    load_inference_logs,
    log_columns,
    log_inference,
)


st.set_page_config(
    page_title="Mental Tiredness Check",
    page_icon="🧠",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;700;800&family=DM+Sans:wght@400;500;700&display=swap');

:root {
    --indigo: #4F46E5;
    --teal: #0EA5A4;
    --amber: #F59E0B;
    --ink: #1E1B4B;
    --ink-soft: #6B6A8F;
    --line: #E4E2F7;
    --good: #4ADE9A;
    --mid: #FFC857;
    --high: #FF6B6B;
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
    font-family: 'DM Sans', sans-serif;
    color: var(--ink);
}
.stApp {
    background:
        radial-gradient(circle at 8% 12%, rgba(79, 70, 229, 0.10), transparent 40%),
        radial-gradient(circle at 92% 30%, rgba(14, 165, 164, 0.12), transparent 40%),
        radial-gradient(circle at 50% 100%, rgba(245, 158, 11, 0.10), transparent 45%),
        #F6F5FF;
    background-attachment: fixed;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1200px; padding-top: 1.5rem; padding-bottom: 3rem; }

/* ---------- Hero ---------- */
.hero {
    position: relative;
    overflow: hidden;
    border-radius: 24px;
    padding: 2.6rem 2.6rem 2.4rem 2.6rem;
    margin-bottom: 1.6rem;
    color: #fff;
    background: linear-gradient(120deg, #2B1B6B 0%, #4F46E5 50%, #0EA5A4 100%);
    box-shadow: 0 18px 40px rgba(79, 70, 229, 0.30);
}
.hero::before {
    content: "";
    position: absolute; right: -70px; top: -90px;
    width: 320px; height: 320px; border-radius: 50%;
    background: radial-gradient(circle, rgba(255, 255, 255, 0.28), transparent 65%);
}
.hero::after {
    content: "";
    position: absolute; right: 120px; bottom: -110px;
    width: 240px; height: 240px; border-radius: 50%;
    border: 38px solid rgba(255, 255, 255, 0.08);
}
.hero h1 {
    font-family: 'Sora', sans-serif !important;
    font-weight: 800 !important;
    font-size: 2.7rem !important;
    line-height: 1.1;
    color: #fff !important;
    margin: 0 0 0.7rem 0;
    padding: 0;
    position: relative; z-index: 1;
}
.hero p {
    max-width: 52ch;
    font-size: 1.08rem;
    line-height: 1.55;
    color: rgba(255, 255, 255, 0.88);
    margin: 0 0 1.3rem 0;
    position: relative; z-index: 1;
}
.pills { display: flex; flex-wrap: wrap; gap: 0.6rem; position: relative; z-index: 1; }
.pill {
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.28);
    padding: 0.35rem 0.9rem;
    border-radius: 999px;
    font-size: 0.88rem;
    font-weight: 500;
}

/* ---------- Section cards ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #fff;
    border: 1px solid var(--line) !important;
    border-radius: 18px;
    padding: 0.8rem 1rem 1rem 1rem;
    box-shadow: 0 8px 24px rgba(79, 70, 229, 0.07);
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.sec-work)   { border-left: 6px solid var(--indigo) !important; }
div[data-testid="stVerticalBlockBorderWrapper"]:has(.sec-health) { border-left: 6px solid var(--teal) !important; }
div[data-testid="stVerticalBlockBorderWrapper"]:has(.sec-env)    { border-left: 6px solid var(--amber) !important; }

.sec { display: flex; align-items: center; gap: 0.85rem; margin-bottom: 0.9rem; }
.badge {
    width: 44px; height: 44px; border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.35rem;
}
.sec-work .badge   { background: rgba(79, 70, 229, 0.12); }
.sec-health .badge { background: rgba(14, 165, 164, 0.14); }
.sec-env .badge    { background: rgba(245, 158, 11, 0.16); }
.sec-title { font-family: 'Sora', sans-serif; font-weight: 700; font-size: 1.15rem; color: var(--ink); }
.sec-sub { font-size: 0.86rem; color: var(--ink-soft); }

/* ---------- Inputs ---------- */
[data-testid="stWidgetLabel"] p { color: var(--ink) !important; font-weight: 500; font-size: 0.9rem; }
div[data-baseweb="input"], div[data-baseweb="select"] > div {
    border-radius: 10px !important;
    border-color: var(--line) !important;
    background: #FAF9FF !important;
}
div[data-baseweb="input"]:focus-within,
div[data-baseweb="select"] > div:focus-within {
    border-color: var(--indigo) !important;
    box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.16) !important;
}
[data-testid="stSlider"] [role="slider"] {
    background: var(--indigo) !important;
    border-color: var(--indigo) !important;
}

/* ---------- Predict button ---------- */
div.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #FF8A4C, #F2477F);
    color: #fff;
    font-family: 'Sora', sans-serif;
    font-weight: 700;
    font-size: 1.05rem;
    border: none;
    border-radius: 14px;
    padding: 0.9rem 0;
    box-shadow: 0 10px 24px rgba(242, 71, 127, 0.35);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
div.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 14px 30px rgba(242, 71, 127, 0.45);
    color: #fff;
}
div.stButton > button:focus-visible { outline: 3px solid var(--indigo); outline-offset: 3px; }

/* ---------- Result card ---------- */
.result {
    margin-top: 1rem;
    border-radius: 22px;
    padding: 1.6rem 1.4rem 1.4rem 1.4rem;
    color: #fff;
    background: linear-gradient(165deg, #1B1450 0%, #2A1F7A 55%, #0B5560 100%);
    box-shadow: 0 18px 40px rgba(27, 20, 80, 0.35);
    text-align: center;
}
.result .label { font-size: 0.9rem; color: rgba(255, 255, 255, 0.7); margin-bottom: 0.2rem; }
.result .level { font-family: 'Sora', sans-serif; font-weight: 700; font-size: 1.45rem; margin-top: 0.1rem; }
.result .msg { font-size: 0.93rem; color: rgba(255, 255, 255, 0.78); margin-top: 0.35rem; line-height: 1.45; }

.gauge-fill { stroke-dashoffset: var(--off); animation: fill 1.3s cubic-bezier(.2, .8, .2, 1); }
@keyframes fill { from { stroke-dashoffset: 100; } }
@media (prefers-reduced-motion: reduce) { .gauge-fill { animation: none; } }

.legend { display: flex; justify-content: center; gap: 0.9rem; margin-top: 0.9rem; font-size: 0.78rem; color: rgba(255, 255, 255, 0.7); }
.legend span::before {
    content: ""; display: inline-block; width: 9px; height: 9px;
    border-radius: 50%; margin-right: 0.35rem; background: var(--c);
}

.glance { display: grid; grid-template-columns: 1fr 1fr; gap: 0.6rem; margin-top: 1.2rem; text-align: left; }
.chip { background: rgba(255, 255, 255, 0.09); border-radius: 12px; padding: 0.55rem 0.8rem; }
.chip .k { font-size: 0.76rem; color: rgba(255, 255, 255, 0.65); }
.chip .v { font-family: 'Sora', sans-serif; font-weight: 700; font-size: 1.05rem; }

.tips { margin-top: 1.2rem; text-align: left; }
.tips .tip-title { font-family: 'Sora', sans-serif; font-weight: 700; font-size: 0.98rem; margin-bottom: 0.55rem; }
.tip {
    background: rgba(255, 255, 255, 0.09);
    border-left: 4px solid var(--mid);
    border-radius: 10px;
    padding: 0.55rem 0.8rem;
    margin-bottom: 0.5rem;
    font-size: 0.88rem;
    line-height: 1.4;
}

.note { text-align: center; color: var(--ink-soft); font-size: 0.8rem; margin-top: 0.7rem; }

@media (max-width: 640px) {
    .hero { padding: 1.8rem 1.4rem; }
    .hero h1 { font-size: 2rem !important; }
}
</style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Paths and loaders (model + reports saved by the DVC pipeline)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
CANDIDATES = [
    BASE_DIR / "models" / "model.pkl",
    BASE_DIR / "model.pkl",
    BASE_DIR / "best_mental_tiredness_model.joblib",
]
MODEL_PATH = next((p for p in CANDIDATES if p.exists()), CANDIDATES[0])
SELECTION_PATH = BASE_DIR / "reports" / "model_selection.json"
METRICS_PATH = BASE_DIR / "reports" / "metrics.json"
COMPARISON_PATH = BASE_DIR / "reports" / "model_comparison.csv"


@st.cache_resource
def load_champion_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_reports():
    selection, metrics = None, None
    if SELECTION_PATH.exists():
        with open(SELECTION_PATH, "r", encoding="utf-8") as f:
            selection = json.load(f)
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return selection, metrics


@st.cache_data
def load_reference():
    """Training features (X_train) and target (y_train) used as the drift baseline."""
    ref_df, ref_target = None, None
    if Path(REFERENCE_DATA_PATH).exists():
        ref_df = pd.read_csv(REFERENCE_DATA_PATH)
    if Path(REFERENCE_TARGET_PATH).exists():
        ref_target = pd.read_csv(REFERENCE_TARGET_PATH)[TARGET]
    return ref_df, ref_target


def pick_metric(metrics, names):
    """Return the first metric found in `names` (case-insensitive), else None."""
    if not metrics:
        return None
    lowered = {str(k).lower(): v for k, v in metrics.items()}
    for name in names:
        value = lowered.get(name)
        if isinstance(value, (int, float)):
            return float(value)
    return None


model = load_champion_model()
selection, metrics = load_reports()
ref_df, ref_target = load_reference()

# Model features = columns of X_train (includes deep_sleep_hours, workload_intensity)
FEATURE_COLUMNS = list(ref_df.columns) if ref_df is not None else None
LOG_COLUMNS = log_columns(FEATURE_COLUMNS or [])

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
MAX_SCORE = 80.0  # dataset scores range roughly from 0 to 77
GOOD, MID, HIGH = "#4ADE9A", "#FFC857", "#FF6B6B"


def level_for(score):
    if score < 20:
        return "Low tiredness", GOOD, "You seem well rested. Keep up the routine."
    if score < 40:
        return "Moderate tiredness", MID, "Regular breaks should help you stay sharp."
    return "High tiredness", HIGH, "Rest, more sleep and fewer context switches may help."


def build_tips(d):
    tips = []
    if d["sleep_hours"] < 7:
        tips.append(f"Sleep is {d['sleep_hours']:.1f} h. Most adults do better with 7 to 9 h.")
    if d["deep_sleep_pct"] < 15:
        tips.append("Deep sleep share is low, which can leave you less rested.")
    if d["caffeine_mg"] > 300:
        tips.append("Caffeine is high. Cutting back, especially late in the day, can help.")
    if d["break_frequency"] < 4:
        tips.append("Few breaks today. Short, regular breaks reduce mental fatigue.")
    if d["context_switch_count"] > 10:
        tips.append("Many context switches. Batching similar tasks can lower the load.")
    if d["notifications_received"] > 80:
        tips.append("Lots of notifications. Muting non-urgent ones protects focus.")
    if d["hydration_l"] < 1.5:
        tips.append("Hydration is low. Aim for steady water intake through the day.")
    if d["screen_time_min"] > 480:
        tips.append("Screen time is long. Look away from the screen every 20 minutes.")
    return tips[:4]


def result_html(score, glance=None, tips=None):
    if score is None:
        frac, colour = 0.0, "rgba(255,255,255,0.15)"
        number, level = "–", "Ready when you are"
        msg = "Fill in your day on the left, then press Predict."
    else:
        frac = min(score / MAX_SCORE, 1.0)
        level, colour, msg = level_for(score)
        number = f"{score:.1f}"

    offset = 100 - frac * 100  # path uses pathLength=100

    glance_block = ""
    if glance:
        chips = "".join(
            f'<div class="chip"><div class="k">{k}</div><div class="v">{v}</div></div>'
            for k, v in glance.items()
        )
        glance_block = f'<div class="glance">{chips}</div>'

    tips_block = ""
    if tips:
        rows = "".join(f'<div class="tip">{t}</div>' for t in tips)
        tips_block = f'<div class="tips"><div class="tip-title">What may be adding to it</div>{rows}</div>'

    return (
        '<div class="result">'
        '<div class="label">Your mental tiredness score</div>'
        '<svg viewBox="0 0 200 120" width="100%" style="max-width:300px">'
        '<path d="M 20 100 A 80 80 0 0 1 180 100" pathLength="100" fill="none" '
        'stroke="rgba(255,255,255,0.15)" stroke-width="16" stroke-linecap="round"/>'
        f'<path class="gauge-fill" d="M 20 100 A 80 80 0 0 1 180 100" pathLength="100" fill="none" '
        f'stroke="{colour}" stroke-width="16" stroke-linecap="round" '
        f'stroke-dasharray="100" style="--off:{offset:.1f}"/>'
        f'<text x="100" y="94" text-anchor="middle" font-family="Sora, sans-serif" '
        f'font-size="40" font-weight="800" fill="#FFFFFF">{number}</text>'
        '<text x="20" y="117" text-anchor="middle" font-size="9" fill="rgba(255,255,255,0.6)">0</text>'
        f'<text x="180" y="117" text-anchor="middle" font-size="9" fill="rgba(255,255,255,0.6)">{int(MAX_SCORE)}</text>'
        "</svg>"
        f'<div class="level" style="color:{colour if score is not None else "#fff"}">{level}</div>'
        f'<div class="msg">{msg}</div>'
        f'<div class="legend"><span style="--c:{GOOD}">Low</span>'
        f'<span style="--c:{MID}">Moderate</span><span style="--c:{HIGH}">High</span></div>'
        f"{glance_block}{tips_block}"
        "</div>"
    )



# ---------------------------------------------------------------------------
# Sidebar: MLOps model lineage and system info
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🧠 MLOps Platform")
    st.caption("Automated Champion Model Serving")

    if selection and "champion" in selection:
        champ = selection["champion"]
        crit = champ.get("criteria", {}) or {}
        st.subheader("🏆 Active Champion")
        st.info(f"**Model:** {champ.get('display_name', champ.get('model_name'))}")

        col_a, col_b = st.columns(2)
        with col_a:
            rmse = pick_metric(metrics, ["test_rmse", "rmse"])
            r2 = pick_metric(metrics, ["test_r2", "r2"])
            if rmse is not None:
                st.metric("Test RMSE", f"{rmse:.3f}")
            if r2 is not None:
                st.metric("Test R²", f"{r2:.3f}")
        with col_b:
            mae = pick_metric(metrics, ["test_mae", "mae"])
            if mae is not None:
                st.metric("Test MAE", f"{mae:.3f}")
            size_mb = crit.get("model_size_mb")
            if isinstance(size_mb, (int, float)):
                st.metric("Size", f"{size_mb:.3f} MB")

        with st.expander("Selection Rationale"):
            st.write(champ.get("explanation", "Selected via multi-criteria rules."))
    else:
        st.warning("Model metadata not found. Run `dvc repro` to build.")

    st.divider()
    st.subheader("📡 Live Monitoring")
    sidebar_logs = load_inference_logs(INFERENCE_LOG_PATH, LOG_COLUMNS)
    st.metric("Logged Inferences", len(sidebar_logs))

    st.caption("Powered by DVC, MLflow, Optuna & Streamlit")

# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="hero">
<h1>🧠 How tired is your mind today?</h1>
<p>Tell us how your day went. The model estimates your mental tiredness score and points out what may be driving it.</p>
<div class="pills"><span class="pill">17 inputs</span><span class="pill">Instant result</span><span class="pill">Personal tips</span></div>
</div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Main application tabs
# ---------------------------------------------------------------------------
tab_predict, tab_metrics, tab_monitoring = st.tabs([
    "🧠 Live Inference",
    "📊 Model Lineage & Metrics",
    "🛡️ Data Drift & Monitoring",
])

# ------------------ TAB 1: PREDICTION ------------------
with tab_predict:
    if model is None:
        st.error(
            f"Champion model not found at `{MODEL_PATH}`. "
            "Please run `dvc repro` to train and select the champion model."
        )
    else:

        left, right = st.columns([2, 1], gap="large")

        # ---------------------------------------------------------------------------
        # Inputs (left)
        # ---------------------------------------------------------------------------
        with left:
            with st.container(border=True):
                st.markdown(
                    '<div class="sec sec-work"><div class="badge">💼</div><div>'
                    '<div class="sec-title">Work activity</div>'
                    '<div class="sec-sub">How busy and fragmented your day was</div></div></div>',
                    unsafe_allow_html=True,
                )
                c1, c2 = st.columns(2)
                with c1:
                    number_of_decisions_made = st.number_input("Decisions made", min_value=0, value=120, step=1)
                    context_switch_count = st.number_input("Context switches", min_value=0, value=8, step=1)
                    notifications_received = st.number_input("Notifications received", min_value=0, value=65, step=1)
                    screen_time_min = st.number_input("Screen time (min)", min_value=0.0, value=300.0, step=10.0)
                with c2:
                    deep_work_min = st.number_input("Deep work (min)", min_value=0.0, value=95.0, step=5.0)
                    break_frequency = st.number_input("Breaks taken", min_value=0, value=4, step=1)
                    task_complexity_avg = st.slider("Average task complexity", 1.0, 10.0, 5.5, 0.1)
                    workload_score = st.slider("Workload score", 1.0, 10.0, 5.7, 0.1)

            with st.container(border=True):
                st.markdown(
                    '<div class="sec sec-health"><div class="badge">😴</div><div>'
                    '<div class="sec-title">Health and lifestyle</div>'
                    '<div class="sec-sub">Sleep, fuel and mood</div></div></div>',
                    unsafe_allow_html=True,
                )
                c3, c4 = st.columns(2)
                with c3:
                    sleep_hours = st.slider("Sleep (hours)", 0.0, 14.0, 6.9, 0.1)
                    deep_sleep_pct = st.slider("Deep sleep (%)", 0.0, 60.0, 19.0, 0.5)
                with c4:
                    caffeine_mg = st.number_input("Caffeine (mg)", min_value=0.0, value=129.0, step=10.0)
                    hydration_l = st.number_input("Hydration (litres)", min_value=0.0, value=1.9, step=0.1)
                mood = st.radio("Mood", ["Happy", "Neutral", "Low"], index=1, horizontal=True)

            with st.container(border=True):
                st.markdown(
                    '<div class="sec sec-env"><div class="badge">🏢</div><div>'
                    '<div class="sec-title">Environment</div>'
                    '<div class="sec-sub">Where and how you worked</div></div></div>',
                    unsafe_allow_html=True,
                )
                c5, c6 = st.columns(2)
                with c5:
                    work_type = st.selectbox("Work type", ["Office", "Remote", "Manual", "Student"])
                    work_environment = st.selectbox("Work environment", ["Quiet", "Moderate Noise", "Noisy"])
                with c6:
                    noise_level_db = st.number_input("Noise level (dB)", min_value=0.0, value=48.0, step=1.0)
                    temperature_c = st.number_input("Temperature (°C)", min_value=0.0, value=23.0, step=0.5)

        # ---------------------------------------------------------------------------
        # Predict (right)
        # ---------------------------------------------------------------------------
        with right:
            predict_clicked = st.button("Predict my score", type="primary")

            if predict_clicked:
                input_data = pd.DataFrame({
                    "number_of_decisions_made": [number_of_decisions_made],
                    "context_switch_count": [context_switch_count],
                    "notifications_received": [notifications_received],
                    "screen_time_min": [screen_time_min],
                    "deep_work_min": [deep_work_min],
                    "task_complexity_avg": [task_complexity_avg],
                    "caffeine_mg": [caffeine_mg],
                    "break_frequency": [break_frequency],
                    "sleep_hours": [sleep_hours],
                    "deep_sleep_pct": [deep_sleep_pct],
                    "hydration_l": [hydration_l],
                    "mood": [mood],
                    "work_type": [work_type],
                    "work_environment": [work_environment],
                    "noise_level_db": [noise_level_db],
                    "temperature_c": [temperature_c],
                    "workload_score": [workload_score],
                })

                # Same engineered features used during training
                input_data["deep_sleep_hours"] = input_data["sleep_hours"] * (input_data["deep_sleep_pct"] / 100.0)
                input_data["workload_intensity"] = input_data["workload_score"] * input_data["context_switch_count"]

                score = max(float(model.predict(input_data)[0]), 0.0)  # score cannot be negative

                # Log inference to the monitoring store (used by the drift tab)
                try:
                    log_inference(input_data, score, FEATURE_COLUMNS or list(input_data.columns))
                except Exception as exc:  # logging must never break the prediction
                    st.warning(f"Could not write the monitoring log: {exc}")
                st.session_state["score"] = score
                st.session_state["glance"] = {
                    "Sleep": f"{sleep_hours:.1f} h",
                    "Breaks": f"{break_frequency}",
                    "Caffeine": f"{caffeine_mg:.0f} mg",
                    "Screen time": f"{screen_time_min / 60:.1f} h",
                }
                st.session_state["tips"] = build_tips({
                    "sleep_hours": sleep_hours,
                    "deep_sleep_pct": deep_sleep_pct,
                    "caffeine_mg": caffeine_mg,
                    "break_frequency": break_frequency,
                    "context_switch_count": context_switch_count,
                    "notifications_received": notifications_received,
                    "hydration_l": hydration_l,
                    "screen_time_min": screen_time_min,
                })

            st.markdown(
                result_html(
                    st.session_state.get("score"),
                    st.session_state.get("glance"),
                    st.session_state.get("tips"),
                ),
                unsafe_allow_html=True,
            )

# ------------------ TAB 2: MODEL LINEAGE & METRICS ------------------
with tab_metrics:
    st.header("Model Lineage & Multi-Criteria Benchmark")
    st.write("All candidate models were evaluated to pick the optimal production champion:")

    if COMPARISON_PATH.exists():
        st.dataframe(pd.read_csv(COMPARISON_PATH))
    elif selection:
        st.json(selection)
    else:
        st.info("Run `dvc repro` to generate comparison metrics.")

    if metrics:
        with st.expander("Champion test metrics"):
            st.json(metrics)

# ------------------ TAB 3: DATA DRIFT MONITORING ------------------
with tab_monitoring:
    st.header("Production Data Drift & Quality Monitoring")
    st.write(
        "Production inputs are compared with the training features. Numeric features use the "
        "**Kolmogorov-Smirnov (KS) two-sample test** and categorical features use a "
        "**chi-square test**. The predicted score is also compared with the training target "
        "(prediction drift, reported separately)."
    )

    run_check = st.button("Run Drift Check", type="primary")

    log_df = load_inference_logs(INFERENCE_LOG_PATH, LOG_COLUMNS)
    if log_df.empty:
        st.info("No production inferences logged yet. Head over to the 'Live Inference' tab to submit predictions.")
    else:
        st.write(f"**Total production records logged:** `{len(log_df)}`")

        if ref_df is None:
            st.warning(f"Reference data not found at `{REFERENCE_DATA_PATH}`. Run `dvc repro` first.")
        elif run_check or len(log_df) >= 5:
            report = analyze_drift(ref_df, log_df, reference_target=ref_target)

            status_color = "red" if report["dataset_drift_detected"] else "green"
            status_msg = "⚠️ DRIFT DETECTED" if report["dataset_drift_detected"] else "✅ HEALTHY DISTRIBUTION"

            st.markdown(f"#### Status: :{status_color}[{status_msg}]")
            st.write(
                f"Drifted features: **{report['drifted_features']} / {report['total_features']}** "
                f"({report['drift_share_pct']}%)"
            )

            def drift_row(name, d):
                return {
                    "Feature": name,
                    "Test": d["test"],
                    "Status": "DRIFT ⚠️" if d["drift_detected"] else "HEALTHY ✅",
                    "p-value": round(d["p_value"], 4),
                    "Statistic": round(d["statistic"], 4),
                    "Reference": d["reference_summary"],
                    "Production": d["current_summary"],
                    "Shift": d["shift_text"],
                }

            st.dataframe(
                pd.DataFrame([drift_row(f, d) for f, d in report["features"].items()]),
                hide_index=True,
            )

            if report.get("prediction_drift"):
                st.write("##### Prediction drift (predicted score vs training target)")
                st.dataframe(
                    pd.DataFrame([drift_row("predicted_score", report["prediction_drift"])]),
                    hide_index=True,
                )

        with st.expander("View Recent Production Logs (Last 10 Requests)"):
            st.dataframe(log_df.tail(10))