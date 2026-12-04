
from pathlib import Path
import json
import time

import joblib
import pandas as pd
import streamlit as st

from src.feature_engineering import create_features
from src.monitor_drift import monitor_data_drift


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "model.pkl"
FEATURES_PATH = ROOT / "models" / "input_features.json"

RAW_DATA_PATH = (
    ROOT / "data" / "raw" /
    "airline_passenger_satisfaction.csv"
)

METRICS_PATH = ROOT / "reports" / "metrics.json"
SELECTION_PATH = ROOT / "reports" / "model_selection.json"
COMPARISON_PATH = ROOT / "reports" / "model_comparison.csv"

MONITORING_PATH = ROOT / "data" / "monitoring"
DRIFT_REPORT_PATH = MONITORING_PATH / "drift_report.json"
INFERENCE_LOG_PATH = MONITORING_PATH / "inference_logs.csv"


# --------------------------------------------------
# 2. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Airline MLOps Platform",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# 3. LOAD MODEL AND DATA
# --------------------------------------------------

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Run model_building.py first."
        )

    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            "Input features file not found."
        )

    model = joblib.load(MODEL_PATH)

    with open(FEATURES_PATH, "r", encoding="utf-8") as file:
        features = json.load(file)

    return model, features


@st.cache_data
def load_reference_data():

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATA_PATH}"
        )

    return pd.read_csv(RAW_DATA_PATH)


def load_json(path):

    if path.exists():
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    return {}


# --------------------------------------------------
# 4. INFERENCE LOGGING
# --------------------------------------------------

def log_inference(input_values, prediction, latency):

    MONITORING_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    record = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "prediction": str(prediction),
        "latency_ms": round(latency, 3),
        "input_data": json.dumps(input_values)
    }

    new_log = pd.DataFrame([record])

    if INFERENCE_LOG_PATH.exists():
        old_logs = pd.read_csv(INFERENCE_LOG_PATH)
        logs = pd.concat(
            [old_logs, new_log],
            ignore_index=True
        )
    else:
        logs = new_log

    logs.to_csv(INFERENCE_LOG_PATH, index=False)


def get_logged_count():

    if INFERENCE_LOG_PATH.exists():
        return len(pd.read_csv(INFERENCE_LOG_PATH))

    return 0


# --------------------------------------------------
# 5. LOAD PROJECT INFORMATION
# --------------------------------------------------

try:
    model, input_features = load_model()
    reference_df = load_reference_data()

except Exception as error:
    st.error(str(error))
    st.info(
        "Complete model training and save the dataset "
        "before launching the dashboard."
    )
    st.stop()


metrics = load_json(METRICS_PATH)
selection = load_json(SELECTION_PATH)

model_name = selection.get(
    "best_model",
    type(model).__name__
)

validation_accuracy = selection.get(
    "best_cv_accuracy",
    0
)

test_accuracy = metrics.get(
    "accuracy",
    selection.get("test_accuracy", 0)
)

model_size = MODEL_PATH.stat().st_size / (1024 * 1024)

logged_count = get_logged_count()


# --------------------------------------------------
# 6. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("🌸 MLOps Platform")

    st.caption("Automated Champion Model Serving")

    st.divider()

    st.subheader("🏆 Active Champion")

    st.info(f"**Model:** {model_name}")

    col1, col2 = st.columns(2)

    col1.metric(
        "Val Acc",
        f"{validation_accuracy * 100:.1f}%"
    )

    col2.metric(
        "Test Acc",
        f"{test_accuracy * 100:.1f}%"
    )

    col3, col4 = st.columns(2)

    col3.metric(
        "Model Size",
        f"{model_size:.3f} MB"
    )

    col4.metric(
        "Logged Inferences",
        logged_count
    )

    with st.expander("Selection Rationale"):

        st.write(
            f"**Selected Model:** {model_name}"
        )

        st.write(
            f"**Cross Validation Accuracy:** "
            f"{validation_accuracy * 100:.2f}%"
        )

        st.write(
            f"**Test Accuracy:** "
            f"{test_accuracy * 100:.2f}%"
        )

        st.caption(
            "Champion is selected using the model "
            "comparison performed during training."
        )

    st.divider()

    st.subheader("🔬 Live Monitoring")

    st.metric(
        "Logged Inferences",
        logged_count
    )

    st.caption(
        "Powered by DVC, MLflow, Scikit-learn & Streamlit"
    )


# --------------------------------------------------
# 7. MAIN HEADER AND TABS
# --------------------------------------------------

st.title("✈️ Airline Passenger Satisfaction")

st.caption(
    "Automated Machine Learning | Champion Model | "
    "Live Inference | Model Monitoring"
)

tab1, tab2, tab3 = st.tabs([
    "🌸 Live Inference",
    "📊 Model Lineage & Metrics",
    "🛡️ Data Drift & Monitoring"
])


# ==================================================
# TAB 1: LIVE INFERENCE
# ==================================================

with tab1:

    st.header("Airline Passenger Satisfaction Prediction")

    st.write(
        "Enter passenger details below to receive "
        "real-time predictions from the production champion model."
    )

    # Original feature columns (engineered columns are calculated)
    engineered_columns = {
        "Service_Score",
        "Delay_Difference"
    }

    raw_features = [
        feature for feature in input_features
        if feature not in engineered_columns
    ]

    # Remove target and ID columns
    raw_features = [
        feature for feature in raw_features
        if feature.lower() not in [
            "satisfaction",
            "id",
            "unnamed: 0",
            "index"
        ]
    ]

    # Create dynamic input form
    with st.form("passenger_prediction_form"):

        st.subheader("Passenger Details")

        input_values = {}

        columns = st.columns(2)

        for index, feature in enumerate(raw_features):

            with columns[index % 2]:

                if feature not in reference_df.columns:

                    st.warning(
                        f"Column not found in reference data: {feature}"
                    )
                    continue

                series = reference_df[feature]
                unique_values = series.dropna().unique()

                if pd.api.types.is_numeric_dtype(series):

                    numeric_values = pd.to_numeric(
                        series,
                        errors="coerce"
                    ).dropna()

                    if numeric_values.empty:
                        default_value = 0.0
                        min_value = 0.0
                        max_value = 100.0
                    else:
                        min_value = float(numeric_values.min())
                        max_value = float(numeric_values.max())
                        default_value = float(numeric_values.median())

                    if min_value == max_value:
                        max_value = min_value + 1.0

                    is_integer = (
                        pd.api.types.is_integer_dtype(series)
                    )

                    if is_integer:
                        input_values[feature] = st.slider(
                            feature,
                            min_value=int(min_value),
                            max_value=int(max_value),
                            value=int(default_value),
                            step=1
                        )
                    else:
                        input_values[feature] = st.slider(
                            feature,
                            min_value=min_value,
                            max_value=max_value,
                            value=default_value,
                            step=0.1,
                            format="%.2f"
                        )

                else:

                    options = [
                        str(value) for value in unique_values
                    ]

                    if options:
                        input_values[feature] = st.selectbox(
                            feature,
                            options
                        )
                    else:
                        input_values[feature] = st.text_input(
                            feature
                        )

        predict_button = st.form_submit_button(
            "🚀 Predict Satisfaction",
            type="primary",
            use_container_width=True
        )

    if predict_button:

        try:

            input_df = pd.DataFrame([input_values])

            # Recreate engineered features
            input_df = create_features(input_df)

            # Match exact training feature order
            input_df = input_df.reindex(
                columns=input_features
            )

            start_time = time.perf_counter()

            prediction = model.predict(input_df)

            latency = (
                time.perf_counter() - start_time
            ) * 1000

            predicted_class = str(prediction[0])

            # Save inference log
            log_inference(
                input_values,
                predicted_class,
                latency
            )

            st.divider()

            st.subheader("Prediction Result")

            if predicted_class.strip().lower() == "satisfied":

                st.success(
                    f"🎉 Passenger is {predicted_class}"
                )

            else:

                st.warning(
                    f"Passenger is {predicted_class}"
                )

            col1, col2 = st.columns(2)

            col1.metric(
                "Prediction",
                predicted_class
            )

            col2.metric(
                "Inference Latency",
                f"{latency:.2f} ms"
            )

            st.subheader("Input Details")
            st.dataframe(
                input_df,
                use_container_width=True
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )


# ==================================================
# TAB 2: MODEL LINEAGE & METRICS
# ==================================================

with tab2:

    st.header("Model Lineage & Metrics")

    st.write(
        "Champion model performance and training comparison."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Champion Model",
        model_name
    )

    col2.metric(
        "Validation Accuracy",
        f"{validation_accuracy * 100:.2f}%"
    )

    col3.metric(
        "Test Accuracy",
        f"{test_accuracy * 100:.2f}%"
    )

    st.divider()

    col1, col2 = st.columns(2)

    col1.metric(
        "Model Size",
        f"{model_size:.3f} MB"
    )

    col2.metric(
        "Logged Predictions",
        logged_count
    )

    st.subheader("Model Selection Rationale")

    st.write(
        f"The selected champion model is **{model_name}**. "
        "It was selected using cross-validation accuracy "
        "during model training."
    )

    st.subheader("Model Comparison")

    if COMPARISON_PATH.exists():

        comparison_df = pd.read_csv(COMPARISON_PATH)

        st.dataframe(
            comparison_df,
            use_container_width=True
        )

        if (
            "model" in comparison_df.columns
            and "cv_accuracy" in comparison_df.columns
        ):

            chart_df = comparison_df.set_index("model")

            st.bar_chart(
                chart_df["cv_accuracy"]
            )

    else:

        st.info(
            "Model comparison report is not available yet."
        )

    st.subheader("Evaluation Metrics")

    if metrics:

        metric_df = pd.DataFrame(
            [
                {
                    "Metric": key.replace("_", " ").title(),
                    "Value": round(value, 4)
                }
                for key, value in metrics.items()
                if isinstance(value, (int, float))
            ]
        )

        st.dataframe(
            metric_df,
            use_container_width=True
        )

    else:

        st.info(
            "Evaluation metrics are not available yet."
        )

    st.subheader("Confusion Matrix")

    confusion_path = (
        ROOT / "reports" / "plots" /
        "confusion_matrix.png"
    )

    if confusion_path.exists():

        st.image(
            str(confusion_path),
            use_container_width=True
        )

    else:

        st.info(
            "Confusion matrix image is not available yet."
        )


# ==================================================
# TAB 3: DATA DRIFT & MONITORING
# ==================================================

with tab3:

    st.header("Data Drift & Monitoring")

    st.write(
        "Compare new passenger data with the original "
        "reference dataset to identify changes in numeric features."
    )

    st.subheader("Upload Current Passenger Data")

    current_file = st.file_uploader(
        "Upload current dataset CSV",
        type=["csv"],
        key="drift_upload"
    )

    if current_file is not None:

        st.write("Uploaded dataset preview")

        current_preview = pd.read_csv(current_file)

        st.dataframe(
            current_preview.head(),
            use_container_width=True
        )

        if st.button(
            "🔍 Run Data Drift Detection",
            type="primary"
        ):

            try:

                MONITORING_PATH.mkdir(
                    parents=True,
                    exist_ok=True
                )

                current_path = (
                    MONITORING_PATH / "current_data.csv"
                )

                current_path.write_bytes(
                    current_file.getvalue()
                )

                report = monitor_data_drift(
                    RAW_DATA_PATH,
                    current_path
                )

                st.success(
                    "Drift monitoring completed successfully!"
                )

                st.rerun()

            except Exception as error:

                st.error(
                    f"Drift monitoring failed: {error}"
                )

    st.divider()

    st.subheader("Drift Monitoring Report")

    if DRIFT_REPORT_PATH.exists():

        drift_report = load_json(
            DRIFT_REPORT_PATH
        )

        status = drift_report.get(
            "overall_status",
            "UNKNOWN"
        )

        features_checked = drift_report.get(
            "features_checked",
            0
        )

        features_with_drift = drift_report.get(
            "features_with_drift",
            0
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Drift Status",
            status
        )

        col2.metric(
            "Features Checked",
            features_checked
        )

        col3.metric(
            "Features With Drift",
            features_with_drift
        )

        if status == "DRIFT_DETECTED":

            st.warning(
                "Data drift detected. Review the affected features."
            )

        elif status == "NO_DRIFT_DETECTED":

            st.success(
                "No data drift detected in the checked features."
            )

        results = drift_report.get("results", [])

        if results:

            drift_df = pd.DataFrame(results)

            st.subheader("Feature-wise Drift Results")

            st.dataframe(
                drift_df,
                use_container_width=True
            )

    else:

        st.info(
            "No drift report available. Upload a current dataset "
            "and run drift detection."
        )

    st.divider()

    st.subheader("Live Inference Logs")

    if INFERENCE_LOG_PATH.exists():

        logs = pd.read_csv(INFERENCE_LOG_PATH)

        st.dataframe(
            logs.tail(100),
            use_container_width=True
        )

        st.download_button(
            "Download Inference Logs",
            data=logs.to_csv(index=False).encode("utf-8"),
            file_name="inference_logs.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No passenger predictions have been logged yet."
        )
