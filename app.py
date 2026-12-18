import json
import sqlite3
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# --------------------------------
# PATHS / CONFIG
# --------------------------------
BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
DEFAULT_CONFIG = {
    "app_name": "Ojas",
    "app_subtitle": "Machine Failure & Anomaly Prediction System",
    "version": "1.0.0",
    "default_model": "Random Forest",
    "risk_thresholds": {"low_max": 0.30, "medium_max": 0.70},
    "history_db": "outputs/history.db",
    "max_history_rows": 5000,
}


def load_config():
    cfg = DEFAULT_CONFIG.copy()
    if CONFIG_PATH.exists():
        try:
            user_cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            cfg.update({k: v for k, v in user_cfg.items() if k in cfg or k == "risk_thresholds"})
            if isinstance(user_cfg.get("risk_thresholds"), dict):
                cfg["risk_thresholds"].update(user_cfg["risk_thresholds"])
        except Exception:
            pass
    return cfg


CONFIG = load_config()
DB_PATH = BASE_DIR / CONFIG.get("history_db", "outputs/history.db")
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------
st.set_page_config(
    page_title=f"{CONFIG.get('app_name', 'Ojas')} | {CONFIG.get('app_subtitle', 'Machine Failure & Anomaly Prediction System')}",
    page_icon=str(BASE_DIR / "assets" / "ojas_logo.png") if (BASE_DIR / "assets" / "ojas_logo.png").exists() else "⚙️",
    layout="wide",
)

# --------------------------------
# STYLES
# --------------------------------
st.markdown(
    """
<style>
    .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
    .small-note {color: #5f6b7a; font-size: 0.9rem;}
    .risk-high {background:#ffe8e8; padding:0.8rem 1rem; border-radius:8px; border-left:5px solid #d62728;}
    .risk-med {background:#fff6dd; padding:0.8rem 1rem; border-radius:8px; border-left:5px solid #f0a202;}
    .risk-low {background:#eaf7ee; padding:0.8rem 1rem; border-radius:8px; border-left:5px solid #2ca02c;}
</style>
""",
    unsafe_allow_html=True,
)

# --------------------------------
# MODEL / DATA LOADING
# --------------------------------
@st.cache_resource
def load_models():
    return {
        "Logistic Regression": joblib.load(BASE_DIR / "logistic_model.pkl"),
        "Random Forest": joblib.load(BASE_DIR / "random_forest_model.pkl"),
        "SVM": joblib.load(BASE_DIR / "svm_model.pkl"),
        "Isolation Forest": joblib.load(BASE_DIR / "isolation_forest_model.pkl"),
        "Preprocessor": joblib.load(BASE_DIR / "preprocessor.pkl"),
        "Features": joblib.load(BASE_DIR / "feature_columns.pkl"),
    }


@st.cache_data
def load_reference_data():
    csv_path = BASE_DIR / "Machine_Predictive_Maintenance.csv"
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    # Handle BOM in column names if present
    df.columns = [c.replace("\ufeff", "") for c in df.columns]
    return df


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            source TEXT NOT NULL,
            model_name TEXT NOT NULL,
            product_type TEXT,
            air_temp REAL,
            process_temp REAL,
            rpm REAL,
            torque REAL,
            tool_wear REAL,
            failure_probability REAL,
            predicted_failure INTEGER,
            anomaly INTEGER,
            risk_band TEXT,
            notes TEXT
        )
        """
    )
    conn.commit()
    return conn


def save_history(rows):
    if not rows:
        return
    conn = get_db()
    try:
        conn.executemany(
            """
            INSERT INTO prediction_history (
                ts, source, model_name, product_type, air_temp, process_temp, rpm, torque, tool_wear,
                failure_probability, predicted_failure, anomaly, risk_band, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
        # Trim old rows
        max_rows = int(CONFIG.get("max_history_rows", 5000))
        conn.execute(
            """
            DELETE FROM prediction_history
            WHERE id NOT IN (
                SELECT id FROM prediction_history ORDER BY id DESC LIMIT ?
            )
            """,
            (max_rows,),
        )
        conn.commit()
    finally:
        conn.close()


def load_history(limit=500):
    conn = get_db()
    try:
        df = pd.read_sql_query(
            "SELECT * FROM prediction_history ORDER BY id DESC LIMIT ?",
            conn,
            params=(limit,),
        )
    finally:
        conn.close()
    return df


def clear_history():
    conn = get_db()
    try:
        conn.execute("DELETE FROM prediction_history")
        conn.commit()
    finally:
        conn.close()


try:
    models = load_models()
except Exception as e:
    st.error(f"Could not load model files: {e}")
    st.info(
        "Make sure the .pkl model files are in the same folder as app.py. "
        "If you moved the app, copy the model files too."
    )
    st.stop()

reference_df = load_reference_data()
FEATURES = list(models["Features"])

# --------------------------------
# HELPERS
# --------------------------------
def normalize_input_df(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data.columns = [c.replace("\ufeff", "").strip() for c in data.columns]

    # Common alternate column names
    rename_map = {
        "type": "Type",
        "Product Type": "Type",
        "product_type": "Type",
        "Air temperature": "Air temperature [K]",
        "air_temp": "Air temperature [K]",
        "Process temperature": "Process temperature [K]",
        "process_temp": "Process temperature [K]",
        "Rotational speed": "Rotational speed [rpm]",
        "rpm": "Rotational speed [rpm]",
        "Torque": "Torque [Nm]",
        "torque": "Torque [Nm]",
        "Tool wear": "Tool wear [min]",
        "tool_wear": "Tool wear [min]",
    }
    for k, v in rename_map.items():
        if k in data.columns and v not in data.columns:
            data = data.rename(columns={k: v})

    return data


def validate_input(df: pd.DataFrame):
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        return False, f"Missing required columns: {missing}"
    out = df[FEATURES].copy()
    # Coerce numeric columns
    numeric_cols = [c for c in FEATURES if c != "Type"]
    for c in numeric_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    if out[numeric_cols].isna().any().any():
        bad = out[numeric_cols].columns[out[numeric_cols].isna().any()].tolist()
        return False, f"Non-numeric or missing values found in: {bad}"
    # Validate Type
    out["Type"] = out["Type"].astype(str).str.strip().str.upper()
    allowed = {"L", "M", "H"}
    if not out["Type"].isin(allowed).all():
        bad_vals = sorted(set(out.loc[~out["Type"].isin(allowed), "Type"].astype(str).tolist()))[:5]
        return False, f"Invalid Type values: {bad_vals}. Allowed: L, M, H."
    # Basic range warnings (not hard failures)
    warnings = []
    ranges = {
        "Air temperature [K]": (250, 350),
        "Process temperature [K]": (250, 400),
        "Rotational speed [rpm]": (0, 5000),
        "Torque [Nm]": (0, 250),
        "Tool wear [min]": (0, 300),
    }
    for col, (lo, hi) in ranges.items():
        if (out[col] < lo).any() or (out[col] > hi).any():
            warnings.append(f"{col} has values outside typical range [{lo}, {hi}].")
    return True, (out, warnings)


def risk_band(prob: float) -> str:
    low_max = float(CONFIG["risk_thresholds"].get("low_max", 0.3))
    med_max = float(CONFIG["risk_thresholds"].get("medium_max", 0.7))
    if prob < low_max:
        return "Low"
    if prob < med_max:
        return "Medium"
    return "High"


def risk_color(band: str) -> str:
    return {"Low": "#2ca02c", "Medium": "#f0a202", "High": "#d62728"}.get(band, "#555")


def get_recommendations(row: pd.Series, prob: float, anomaly_flag: bool):
    recs = []
    band = risk_band(prob)
    if band == "High":
        recs.append("Schedule immediate inspection before next production cycle.")
        recs.append("Reduce load/speed until the machine is checked.")
    elif band == "Medium":
        recs.append("Plan preventive maintenance soon and monitor this machine closely.")
    else:
        recs.append("No urgent action indicated. Continue routine monitoring.")

    if anomaly_flag:
        recs.append("Anomaly detected: compare sensor readings with a known-good baseline and check sensor calibration.")

    # Simple rule-based hints from feature values
    try:
        if float(row.get("Tool wear [min]", 0)) >= 200:
            recs.append("High tool wear detected: inspect/replace tool to avoid wear-related failure.")
        if float(row.get("Torque [Nm]", 0)) >= 60:
            recs.append("High torque detected: check for overload, friction, or material/feed issues.")
        if float(row.get("Rotational speed [rpm]", 0)) <= 1300:
            recs.append("Low rotational speed with load can indicate process strain; verify operating settings.")
        air = float(row.get("Air temperature [K]", 0))
        proc = float(row.get("Process temperature [K]", 0))
        if proc - air >= 12:
            recs.append("Large process-air temperature gap: check cooling/heat dissipation.")
    except Exception:
        pass

    # Deduplicate while preserving order
    seen = set()
    out = []
    for r in recs:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


def analyze_machine(data: pd.DataFrame, model_choice: str):
    data = data[FEATURES].copy()
    # Ensure dtypes
    for c in FEATURES:
        if c != "Type":
            data[c] = pd.to_numeric(data[c], errors="coerce")
    data["Type"] = data["Type"].astype(str).str.upper()

    if model_choice == "Logistic Regression":
        processed = models["Preprocessor"].transform(data)
        failure_model = models["Logistic Regression"]
        probability = failure_model.predict_proba(processed)[:, 1]
        prediction = failure_model.predict(processed)
    else:
        failure_model = models[model_choice]
        probability = failure_model.predict_proba(data)[:, 1]
        prediction = failure_model.predict(data)

    anomaly_data = models["Preprocessor"].transform(data)
    anomaly_result = models["Isolation Forest"].predict(anomaly_data)  # -1 anomaly, 1 normal
    return np.asarray(prediction).astype(int), np.asarray(probability).astype(float), np.asarray(anomaly_result).astype(int)


def make_result_frame(input_df: pd.DataFrame, model_choice: str):
    pred, prob, anomaly = analyze_machine(input_df, model_choice)
    results = input_df[FEATURES].copy().reset_index(drop=True)
    results["Model"] = model_choice
    results["Predicted Failure"] = pred
    results["Failure Probability"] = prob
    results["Risk Band"] = [risk_band(p) for p in prob]
    results["Anomaly"] = (anomaly == -1)
    results["Anomaly Score Flag"] = anomaly
    return results


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def read_uploaded_table(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(uploaded_file)
    raise ValueError("Unsupported file type. Please upload CSV or Excel.")


# --------------------------------
# STARTUP SPLASH (shown once per browser session)
# --------------------------------
LOGO_PATH = BASE_DIR / "assets" / "ojas_logo.png"
SPLASH_PATH = BASE_DIR / "assets" / "ojas_splash.png"
APP_NAME = CONFIG.get("app_name", "Ojas")
APP_SUBTITLE = CONFIG.get("app_subtitle", "Machine Failure & Anomaly Prediction System")

if "ojas_started" not in st.session_state:
    st.session_state["ojas_started"] = False

if not st.session_state["ojas_started"]:
    st.markdown(
        """
<style>
    .block-container {padding-top: 3rem;}
    div.stButton > button {
        background: linear-gradient(90deg, #0078ff, #00e5ff);
        color: #041020; border: none; font-weight: 700;
        padding: 0.8rem 2.2rem; border-radius: 10px; font-size: 1.05rem;
    }
    div.stButton > button:hover {filter: brightness(1.08); color: #041020;}
</style>
""",
        unsafe_allow_html=True,
    )
    if SPLASH_PATH.exists():
        st.image(str(SPLASH_PATH), use_container_width=True)
    else:
        st.title(f"⚙️ {APP_NAME}")
        st.caption(APP_SUBTITLE)

    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        st.markdown(
            f"<div style='text-align:center; color:#5f6b7a; margin-top:0.4rem;'>"
            f"Local predictive maintenance intelligence · v{CONFIG.get('version', '1.0.0')}</div>",
            unsafe_allow_html=True,
        )
        if st.button("Launch Ojas", use_container_width=True):
            st.session_state["ojas_started"] = True
            st.rerun()
    st.stop()

# --------------------------------
# HEADER / SIDEBAR
# --------------------------------
h1, h2 = st.columns([1, 9])
with h1:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=92)
with h2:
    st.markdown(
        f"<h1 style='margin-bottom:0;'>{APP_NAME}</h1>"
        f"<div style='color:#00a3c4; font-size:1.02rem; font-weight:600;'>{APP_SUBTITLE}</div>",
        unsafe_allow_html=True,
    )
st.caption(f"Version {CONFIG.get('version', '1.0.0')} | Local application | Models loaded from project folder")
st.divider()

if LOGO_PATH.exists():
    st.sidebar.image(str(LOGO_PATH), use_container_width=True)
st.sidebar.markdown(
    f"<div style='text-align:center; font-weight:700; letter-spacing:0.08em; color:#00a3c4;'>OJAS</div>",
    unsafe_allow_html=True,
)
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select section",
    ["Dashboard", "Machine Prediction", "Batch Analysis", "History", "Settings / About"],
)

model_choice = st.sidebar.selectbox(
    "Prediction model",
    ["Random Forest", "Logistic Regression", "SVM"],
    index=["Random Forest", "Logistic Regression", "SVM"].index(
        CONFIG.get("default_model", "Random Forest")
        if CONFIG.get("default_model", "Random Forest") in ["Random Forest", "Logistic Regression", "SVM"]
        else "Random Forest"
    ),
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Risk thresholds**")
low_max = float(CONFIG["risk_thresholds"].get("low_max", 0.3))
med_max = float(CONFIG["risk_thresholds"].get("medium_max", 0.7))
st.sidebar.write(f"Low: < {low_max:.0%}")
st.sidebar.write(f"Medium: {low_max:.0%} - {med_max:.0%}")
st.sidebar.write(f"High: > {med_max:.0%}")
st.sidebar.caption("Edit config.json to change defaults.")
# --------------------------------
# DASHBOARD
# --------------------------------
if page == "Dashboard":
    st.subheader("System Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ML Models", "3")
    c2.metric("Anomaly Detector", "Isolation Forest")
    c3.metric("Input Features", str(len(FEATURES)))
    history_df = load_history(limit=5000)
    c4.metric("Saved Predictions", str(len(history_df)))

    st.markdown("### What this app does")
    st.write(
        "This tool estimates machine failure risk from sensor/process readings and flags unusual operating patterns. "
        "It is designed for decision support (prioritizing inspection and maintenance), not as a certified safety system."
    )

    if reference_df is not None:
        st.markdown("### Reference dataset snapshot")
        ref = reference_df.copy()
        ref.columns = [c.replace("\ufeff", "") for c in ref.columns]
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Rows", f"{len(ref):,}")
        if "Machine failure" in ref.columns:
            fail_rate = float(pd.to_numeric(ref["Machine failure"], errors="coerce").fillna(0).mean())
            d2.metric("Observed Failure Rate", f"{fail_rate:.2%}")
            d3.metric("Failure Cases", int(pd.to_numeric(ref["Machine failure"], errors="coerce").fillna(0).sum()))
        else:
            d2.metric("Observed Failure Rate", "N/A")
            d3.metric("Failure Cases", "N/A")
        d4.metric("Columns", str(len(ref.columns)))

        with st.expander("Preview reference data"):
            st.dataframe(ref.head(25), use_container_width=True)

        # Show distribution chart if available
        if "Machine failure" in ref.columns:
            counts = ref["Machine failure"].value_counts().sort_index().rename(index={0: "No Failure (0)", 1: "Failure (1)"})
            fig = px.bar(x=counts.index.astype(str), y=counts.values, labels={"x": "Class", "y": "Count"},
                         title="Reference Dataset: Failure Class Distribution", color=counts.index.astype(str),
                         color_discrete_sequence=["#2ca02c", "#d62728"])
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Reference dataset (Machine_Predictive_Maintenance.csv) not found in the app folder.")

    st.markdown("### Supported input features")
    st.code(", ".join(FEATURES), language="text")
    st.markdown(
        """
**How to use**
1. Go to **Machine Prediction** for a single machine reading.
2. Go to **Batch Analysis** to upload a CSV/Excel file with many machines/readings.
3. Review recommendations and download results.
4. Check **History** for past predictions saved on this computer.
"""
    )

# --------------------------------
# MACHINE PREDICTION
# --------------------------------
elif page == "Machine Prediction":
    st.subheader("Individual Machine Analysis")
    st.write("Enter machine measurements to get a failure-risk estimate, anomaly flag, and maintenance suggestions.")

    colA, colB = st.columns([2, 1])
    with colB:
        st.markdown("#### Quick guide")
        st.markdown(
            "- **Type**: product quality variant (L/M/H)\n"
            "- **Air/Process temperature**: Kelvin\n"
            "- **Rotational speed**: rpm\n"
            "- **Torque**: Nm\n"
            "- **Tool wear**: minutes"
        )
        if reference_df is not None and all(c in reference_df.columns for c in FEATURES):
            st.markdown("#### Typical ranges (dataset)")
            ref = reference_df.copy()
            ref.columns = [c.replace("\ufeff", "") for c in ref.columns]
            for col in ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]:
                if col in ref.columns:
                    s = pd.to_numeric(ref[col], errors="coerce")
                    st.caption(f"{col}: {s.min():.0f} - {s.max():.0f} (avg {s.mean():.1f})")

    with colA:
        with st.form("machine_form"):
            product_type = st.selectbox("Product Type", ["L", "M", "H"], index=0)
            c1, c2 = st.columns(2)
            with c1:
                air_temp = st.number_input("Air Temperature [K]", min_value=250.0, max_value=350.0, value=300.0, step=0.1)
                process_temp = st.number_input("Process Temperature [K]", min_value=250.0, max_value=400.0, value=310.0, step=0.1)
                rpm = st.number_input("Rotational Speed [rpm]", min_value=0, max_value=5000, value=1500, step=1)
            with c2:
                torque = st.number_input("Torque [Nm]", min_value=0.0, max_value=250.0, value=40.0, step=0.1)
                tool_wear = st.number_input("Tool Wear [min]", min_value=0, max_value=300, value=100, step=1)
            notes = st.text_input("Notes (optional)", placeholder="e.g., Machine ID, operator note, shift...")
            submitted = st.form_submit_button("Analyze Machine", use_container_width=True)

    if submitted:
        input_data = pd.DataFrame([{
            "Type": product_type,
            "Air temperature [K]": air_temp,
            "Process temperature [K]": process_temp,
            "Rotational speed [rpm]": rpm,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear,
        }])

        ok, payload = validate_input(input_data)
        if not ok:
            st.error(payload)
        else:
            clean_df, warnings = payload
            for w in warnings:
                st.warning(w)

            pred, prob, anomaly = analyze_machine(clean_df, model_choice)
            p = float(prob[0])
            is_fail = int(pred[0]) == 1
            is_anom = int(anomaly[0]) == -1
            band = risk_band(p)

            st.divider()
            st.subheader("Analysis Results")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Model", model_choice)
            m2.metric("Failure Probability", f"{p * 100:.2f}%")
            m3.metric("Risk Band", band)
            m4.metric("Anomaly", "Yes" if is_anom else "No")

            # Gauge chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=p * 100,
                number={"suffix": "%"},
                title={"text": "Predicted Failure Probability"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": risk_color(band)},
                    "steps": [
                        {"range": [0, low_max * 100], "color": "#eaf7ee"},
                        {"range": [low_max * 100, med_max * 100], "color": "#fff6dd"},
                        {"range": [med_max * 100, 100], "color": "#ffe8e8"},
                    ],
                    "threshold": {"line": {"color": "black", "width": 3}, "thickness": 0.75, "value": p * 100},
                },
            ))
            fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=10))
            st.plotly_chart(fig, use_container_width=True)

            r1, r2 = st.columns(2)
            with r1:
                if is_fail:
                    st.error("Model prediction: **Failure likely** (class = 1).")
                else:
                    st.success("Model prediction: **No failure predicted** (class = 0).")
            with r2:
                if is_anom:
                    st.warning("Isolation Forest: **Unusual operating pattern detected**.")
                else:
                    st.success("Isolation Forest: **No anomaly detected**.")

            st.markdown("### Recommended actions")
            recs = get_recommendations(clean_df.iloc[0], p, is_anom)
            for r in recs:
                st.write(f"- {r}")

            # Save to history
            row = (
                datetime.now().isoformat(timespec="seconds"),
                "manual",
                model_choice,
                str(clean_df.iloc[0]["Type"]),
                float(clean_df.iloc[0]["Air temperature [K]"]),
                float(clean_df.iloc[0]["Process temperature [K]"]),
                float(clean_df.iloc[0]["Rotational speed [rpm]"]),
                float(clean_df.iloc[0]["Torque [Nm]"]),
                float(clean_df.iloc[0]["Tool wear [min]"]),
                p,
                is_fail,
                1 if is_anom else 0,
                band,
                notes.strip() or None,
            )
            save_history([row])
            st.caption("Result saved to local history.")

            # Download single result
            out_df = clean_df.copy()
            out_df["Model"] = model_choice
            out_df["Predicted Failure"] = int(is_fail)
            out_df["Failure Probability"] = p
            out_df["Risk Band"] = band
            out_df["Anomaly"] = bool(is_anom)
            out_df["Notes"] = notes.strip()
            st.download_button(
                "Download this result (CSV)",
                data=df_to_csv_bytes(out_df),
                file_name="single_machine_prediction.csv",
                mime="text/csv",
            )

            st.caption("These are model estimates based on the training dataset, not certified industrial safety assessments.")

# --------------------------------
# BATCH ANALYSIS
# --------------------------------
elif page == "Batch Analysis":
    st.subheader("Batch Analysis (CSV / Excel)")
    st.write("Upload a dataset of machine readings to score many rows at once. Useful for shift logs, exported sensor data, or maintenance reviews.")

    with st.expander("Expected columns / template"):
        st.write("Your file must include these columns (extra columns are allowed):")
        st.code(", ".join(FEATURES), language="text")
        template = pd.DataFrame([{
            "Type": "L",
            "Air temperature [K]": 298.1,
            "Process temperature [K]": 308.6,
            "Rotational speed [rpm]": 1551,
            "Torque [Nm]": 42.8,
            "Tool wear [min]": 0,
        }])
        st.download_button("Download CSV template", data=df_to_csv_bytes(template), file_name="machine_input_template.csv", mime="text/csv")

    uploaded_file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx", "xls"])
    if uploaded_file is not None:
        try:
            raw_df = read_uploaded_table(uploaded_file)
            raw_df = normalize_input_df(raw_df)
            st.write("Uploaded dataset preview")
            st.dataframe(raw_df.head(20), use_container_width=True)
            st.caption(f"Rows: {len(raw_df)} | Columns: {len(raw_df.columns)}")

            ok, payload = validate_input(raw_df)
            if not ok:
                st.error(payload)
                st.info("Tip: use the template download above and match column names exactly.")
            else:
                clean_df, warnings = payload
                for w in warnings[:10]:
                    st.warning(w)
                if len(warnings) > 10:
                    st.warning(f"{len(warnings) - 10} more range warnings not shown.")

                if st.button("Analyze Dataset", type="primary"):
                    results = make_result_frame(clean_df, model_choice)

                    st.subheader("Results")
                    # Summary metrics
                    total = len(results)
                    fail_count = int((results["Predicted Failure"] == 1).sum())
                    anom_count = int(results["Anomaly"].sum())
                    high_count = int((results["Risk Band"] == "High").sum())
                    avg_prob = float(results["Failure Probability"].mean()) if total else 0.0

                    s1, s2, s3, s4, s5 = st.columns(5)
                    s1.metric("Rows analyzed", str(total))
                    s2.metric("Predicted failures", str(fail_count))
                    s3.metric("High risk", str(high_count))
                    s4.metric("Anomalies", str(anom_count))
                    s5.metric("Avg failure probability", f"{avg_prob:.2%}")

                    # Charts
                    chart1, chart2 = st.columns(2)
                    with chart1:
                        fig = px.histogram(results, x="Failure Probability", nbins=30, title="Failure Probability Distribution",
                                           color_discrete_sequence=["#4c78a8"])
                        st.plotly_chart(fig, use_container_width=True)
                    with chart2:
                        band_counts = results["Risk Band"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0)
                        fig2 = px.bar(x=band_counts.index, y=band_counts.values, title="Risk Band Counts",
                                      labels={"x": "Risk Band", "y": "Count"},
                                      color=band_counts.index, color_discrete_map={"Low": "#2ca02c", "Medium": "#f0a202", "High": "#d62728"})
                        st.plotly_chart(fig2, use_container_width=True)

                    # Top risky rows
                    st.markdown("### Highest-risk records (top 20)")
                    top = results.sort_values(["Failure Probability", "Anomaly"], ascending=[False, False]).head(20)
                    st.dataframe(top, use_container_width=True)

                    st.markdown("### Full results")
                    st.dataframe(results, use_container_width=True)

                    # Save batch summary rows to history (store per-row)
                    now = datetime.now().isoformat(timespec="seconds")
                    rows = []
                    for _, r in results.iterrows():
                        rows.append((
                            now, "batch", model_choice, str(r["Type"]),
                            float(r["Air temperature [K]"]), float(r["Process temperature [K]"]),
                            float(r["Rotational speed [rpm]"]), float(r["Torque [Nm]"]), float(r["Tool wear [min]"]),
                            float(r["Failure Probability"]), int(r["Predicted Failure"]), 1 if bool(r["Anomaly"]) else 0,
                            str(r["Risk Band"]), f"batch:{uploaded_file.name}",
                        ))
                    # Limit history write size for very large batches
                    save_history(rows[:5000])
                    st.caption(f"Saved {min(len(rows), 5000)} rows to local history.")

                    st.download_button(
                        "Download analysis results (CSV)",
                        data=df_to_csv_bytes(results),
                        file_name="machine_batch_analysis_results.csv",
                        mime="text/csv",
                    )

                    # Filtered downloads
                    failures_only = results[results["Predicted Failure"] == 1]
                    if len(failures_only) > 0:
                        st.download_button(
                            "Download predicted-failure rows only (CSV)",
                            data=df_to_csv_bytes(failures_only),
                            file_name="predicted_failures_only.csv",
                            mime="text/csv",
                        )
        except Exception as e:
            st.error(f"Analysis failed: {e}")
            st.exception(e)
# --------------------------------
# HISTORY
# --------------------------------
elif page == "History":
    st.subheader("Local Prediction History")
    st.write("Predictions saved on this computer (manual and batch runs). Useful for tracking repeated checks and audit trail.")

    hist = load_history(limit=5000)
    if hist.empty:
        st.info("No history yet. Run a prediction from 'Machine Prediction' or 'Batch Analysis'.")
    else:
        # Filters
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            source_filter = st.selectbox("Source", ["All"] + sorted(hist["source"].dropna().unique().tolist()))
        with f2:
            model_filter = st.selectbox("Model", ["All"] + sorted(hist["model_name"].dropna().unique().tolist()))
        with f3:
            risk_filter = st.selectbox("Risk band", ["All", "Low", "Medium", "High"])
        with f4:
            only_anom = st.checkbox("Anomalies only", value=False)

        view = hist.copy()
        if source_filter != "All":
            view = view[view["source"] == source_filter]
        if model_filter != "All":
            view = view[view["model_name"] == model_filter]
        if risk_filter != "All":
            view = view[view["risk_band"] == risk_filter]
        if only_anom:
            view = view[view["anomaly"] == 1]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Records shown", str(len(view)))
        m2.metric("Predicted failures", str(int((view["predicted_failure"] == 1).sum())) if len(view) else "0")
        m3.metric("Anomalies", str(int((view["anomaly"] == 1).sum())) if len(view) else "0")
        m4.metric("Avg failure prob.", f"{(view['failure_probability'].mean() * 100):.2f}%" if len(view) else "N/A")

        st.dataframe(view, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.download_button("Download history (CSV)", data=df_to_csv_bytes(view), file_name="prediction_history.csv", mime="text/csv")
        with c2:
            if st.button("Clear history", type="secondary"):
                clear_history()
                st.success("History cleared.")
                st.rerun()

        if len(view) > 0:
            # Trend chart
            trend = view.copy()
            trend["ts"] = pd.to_datetime(trend["ts"], errors="coerce")
            trend = trend.dropna(subset=["ts"]).sort_values("ts")
            if len(trend) > 1:
                fig = px.line(trend, x="ts", y="failure_probability", color="model_name",
                              title="Failure Probability Over Time (saved runs)", markers=True)
                fig.update_layout(yaxis_tickformat=".0%")
                st.plotly_chart(fig, use_container_width=True)

# --------------------------------
# SETTINGS / ABOUT
# --------------------------------
elif page == "Settings / About":
    st.subheader("Settings / About")

    st.markdown("### App info")
    st.write({
        "App": CONFIG.get("app_name"),
        "Version": CONFIG.get("version"),
        "Default model": CONFIG.get("default_model"),
        "History DB": str(DB_PATH),
        "Features expected": FEATURES,
    })

    st.markdown("### Model files detected")
    model_files = [
        "logistic_model.pkl", "random_forest_model.pkl", "svm_model.pkl",
        "isolation_forest_model.pkl", "preprocessor.pkl", "feature_columns.pkl",
    ]
    status = []
    for f in model_files:
        p = BASE_DIR / f
        status.append({"file": f, "exists": p.exists(), "size_kb": round(p.stat().st_size / 1024, 1) if p.exists() else None})
    st.dataframe(pd.DataFrame(status), use_container_width=True)

    st.markdown("### How to run (desktop/local)")
    st.code(
        """# 1) Open terminal in this project folder
# 2) (optional) activate venv
#    Windows PowerShell: .\\.venv\\Scripts\\Activate.ps1

# 3) Install dependencies
pip install -r requirements.txt

# 4) Run as local desktop-style app (opens browser window)
python desktop_app.py

# OR run plain Streamlit
streamlit run app.py""",
        language="bash",
    )

    st.markdown("### Add your own real-world data")
    st.markdown(
        """
- Use **Batch Analysis** and upload a CSV/Excel file with the same columns as the template.
- Extra columns are okay (they are ignored for prediction).
- You can include machine IDs/notes in extra columns in your source file; keep a copy with IDs alongside downloaded results.
- For best results, collect data with the same sensor units: Kelvin, rpm, Nm, minutes.
- If your real machine uses different sensors/units, the models should be retrained on that data.
"""
    )

    st.markdown("### Notes / limitations")
    st.warning(
        "Predictions are based on the AI4I 2020 predictive maintenance dataset pattern learned by the trained models. "
        "Use as a decision-support tool. Always confirm with domain experts and physical inspection before maintenance/safety actions."
    )

    st.markdown("### Config")
    st.write("Current config (config.json):")
    st.json(CONFIG)
