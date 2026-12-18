
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

from pathlib import Path

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Machine Health Intelligence",
    page_icon="⚙️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

# --------------------------------
# LOAD TRAINED MODELS
# --------------------------------

@st.cache_resource
def load_models():
    return {
        "Logistic Regression": joblib.load(
            BASE_DIR / "logistic_model.pkl"
        ),
        "Random Forest": joblib.load(
            BASE_DIR / "random_forest_model.pkl"
        ),
        "SVM": joblib.load(
            BASE_DIR / "svm_model.pkl"
        ),
        "Isolation Forest": joblib.load(
            BASE_DIR / "isolation_forest_model.pkl"
        ),
        "Preprocessor": joblib.load(
            BASE_DIR / "preprocessor.pkl"
        ),
        "Features": joblib.load(
            BASE_DIR / "feature_columns.pkl"
        )
    }

try:
    models = load_models()
except Exception as e:
    st.error(f"Could not load model files: {e}")
    st.stop()

# --------------------------------
# HEADER
# --------------------------------

st.title("⚙️ Machine Health Intelligence")

st.write(
    "AI-powered predictive maintenance and "
    "machine anomaly detection platform."
)

st.divider()

# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select section",
    [
        "Dashboard",
        "Machine Prediction",
        "CSV Analysis"
    ]
)

model_choice = st.sidebar.selectbox(
    "Select prediction model",
    [
        "Random Forest",
        "Logistic Regression",
        "SVM"
    ]
)

# --------------------------------
# MACHINE INPUT FUNCTION
# --------------------------------

def analyze_machine(data):

    features = models["Features"]

    data = data[features]

    if model_choice == "Logistic Regression":

        processed = models["Preprocessor"].transform(data)

        failure_model = models["Logistic Regression"]

        probability = failure_model.predict_proba(
            processed
        )[:, 1]

        prediction = failure_model.predict(processed)

    else:

        failure_model = models[model_choice]

        probability = failure_model.predict_proba(
            data
        )[:, 1]

        prediction = failure_model.predict(data)

    anomaly_data = models["Preprocessor"].transform(data)

    anomaly_result = models["Isolation Forest"].predict(
        anomaly_data
    )

    return prediction, probability, anomaly_result


# --------------------------------
# DASHBOARD
# --------------------------------

if page == "Dashboard":

    st.subheader("System Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("ML Models", "3")
    col2.metric("Anomaly Detection", "Active")
    col3.metric("Input Features", "6")

    st.info(
        "Upload machine data or enter machine measurements "
        "to begin analysis."
    )

    st.markdown("### Supported machine measurements")

    st.write(
        "- Air temperature\n"
        "- Process temperature\n"
        "- Rotational speed\n"
        "- Torque\n"
        "- Tool wear\n"
        "- Product type"
    )

# --------------------------------
# MACHINE PREDICTION
# --------------------------------

elif page == "Machine Prediction":

    st.subheader("Individual Machine Analysis")

    with st.form("machine_form"):

        product_type = st.selectbox(
            "Product Type",
            ["L", "M", "H"]
        )

        col1, col2 = st.columns(2)

        with col1:

            air_temp = st.number_input(
                "Air Temperature (K)",
                min_value=250.0,
                max_value=350.0,
                value=300.0
            )

            process_temp = st.number_input(
                "Process Temperature (K)",
                min_value=250.0,
                max_value=400.0,
                value=310.0
            )

            rpm = st.number_input(
                "Rotational Speed (rpm)",
                min_value=0,
                max_value=5000,
                value=1500
            )

        with col2:

            torque = st.number_input(
                "Torque (Nm)",
                min_value=0.0,
                max_value=200.0,
                value=40.0
            )

            tool_wear = st.number_input(
                "Tool Wear (min)",
                min_value=0,
                max_value=500,
                value=100
            )

        submitted = st.form_submit_button(
            "Analyze Machine"
        )

    if submitted:

        input_data = pd.DataFrame(
            [{
                "Type": product_type,
                "Air temperature [K]": air_temp,
                "Process temperature [K]": process_temp,
                "Rotational speed [rpm]": rpm,
                "Torque [Nm]": torque,
                "Tool wear [min]": tool_wear
            }]
        )

        prediction, probability, anomaly = analyze_machine(
            input_data
        )

        st.divider()

        st.subheader("Analysis Results")

        c1, c2 = st.columns(2)

        with c1:

            if prediction[0] == 1:
                st.error("Elevated predicted failure risk")
            else:
                st.success("No failure predicted")

            st.metric(
                "Predicted Failure Probability",
                f"{probability[0] * 100:.2f}%"
            )

        with c2:

            if anomaly[0] == -1:
                st.warning("Unusual operating pattern detected")
            else:
                st.success("No anomaly detected")

        st.caption(
            "These are model estimates based on benchmark data, "
            "not certified industrial safety assessments."
        )

# --------------------------------
# CSV ANALYSIS
# --------------------------------

elif page == "CSV Analysis":

    st.subheader("Upload Machine Dataset")

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            st.write("Uploaded dataset preview")
            st.dataframe(df.head())

            required = models["Features"]

            missing = [
                col for col in required
                if col not in df.columns
            ]

            if missing:

                st.error(
                    f"Missing required columns: {missing}"
                )

            else:

                if st.button("Analyze Dataset"):

                    prediction, probability, anomaly = analyze_machine(
                        df[required]
                    )

                    results = df[required].copy()

                    results["Predicted Failure"] = prediction
                    results["Failure Probability"] = probability
                    results["Anomaly"] = (
                        anomaly == -1
                    )

                    st.subheader("Prediction Results")

                    st.dataframe(results)

                    st.metric(
                        "Predicted Failure Records",
                        int(np.sum(prediction == 1))
                    )

                    st.metric(
                        "Anomalous Records",
                        int(np.sum(anomaly == -1))
                    )

                    fig = px.histogram(
                        results,
                        x="Failure Probability",
                        title="Predicted Failure Probability Distribution"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    csv = results.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "Download Analysis Results",
                        data=csv,
                        file_name="machine_analysis.csv",
                        mime="text/csv"
                    )

        except Exception as e:

            st.error(f"Analysis failed: {e}")
