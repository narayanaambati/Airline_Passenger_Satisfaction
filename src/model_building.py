
import json
import pickle
import time
import warnings
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow.models import infer_signature

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import LinearSVC

from data_ingestion import load_data
from data_preprocessing import preprocess_data
from feature_engineering import create_features

warnings.filterwarnings("ignore")

# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
PLOTS_DIR = REPORTS_DIR / "plots"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================================
# 2. MLFLOW SQLITE CONFIGURATION
# ==========================================================

MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"

MLFLOW_TRACKING_URI = (
    f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"
)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

mlflow.set_experiment(
    "Airline_Passenger_Satisfaction"
)

# ==========================================================
# 3. DATA PREPARATION
# ==========================================================

def prepare_data(df):

    df = df.copy()
    df.columns = df.columns.str.strip()

    if "Satisfaction" not in df.columns:
        raise ValueError(
            "Target column 'Satisfaction' not found."
        )

    df = df.drop_duplicates()
    df = df.dropna(subset=["Satisfaction"])

    # Remove ID columns
    id_columns = [
        col for col in df.columns
        if col.lower() in [
            "id",
            "unnamed: 0",
            "passengerid",
            "passenger_id"
        ]
    ]

    df = df.drop(
        columns=id_columns,
        errors="ignore"
    )

    X = df.drop(columns=["Satisfaction"])

    y = (
        df["Satisfaction"]
        .astype(str)
        .str.strip()
    )

    # Remove empty columns
    X = X.dropna(axis=1, how="all")

    # Remove constant columns
    constant_columns = [
        col for col in X.columns
        if X[col].nunique(dropna=True) <= 1
    ]

    X = X.drop(
        columns=constant_columns,
        errors="ignore"
    )

    if X.empty:
        raise ValueError("No usable features found.")

    if y.nunique() < 2:
        raise ValueError(
            "Target must contain at least two classes."
        )

    return X, y

# ==========================================================
# 4. PREPROCESSING PIPELINE
# ==========================================================

def create_preprocessor(X):

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler(with_mean=False)
            )
        ]
    )

    try:
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True
        )
    except TypeError:
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse=True
        )

    categorical_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                encoder
            )
        ]
    )

    transformers = []

    if numeric_features:
        transformers.append(
            (
                "numeric",
                numeric_transformer,
                numeric_features
            )
        )

    if categorical_features:
        transformers.append(
            (
                "categorical",
                categorical_transformer,
                categorical_features
            )
        )

    return ColumnTransformer(
        transformers=transformers
    )

# ==========================================================
# 5. MODEL DEFINITIONS
# ==========================================================

def get_models():

    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            random_state=42
        ),

        "DecisionTree": DecisionTreeClassifier(
            max_depth=15,
            random_state=42
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            random_state=42,
            n_jobs=-1
        ),

        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=200,
            max_depth=20,
            random_state=42,
            n_jobs=-1
        ),

        "LinearSVC": LinearSVC(
            max_iter=3000,
            random_state=42
        )
    }

# ==========================================================
# 6. METRIC CALCULATION
# ==========================================================

def calculate_metrics(y_true, y_pred):

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "precision": float(
            precision_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0
            )
        )
    }

# ==========================================================
# 7. MODEL BUILDING AND MLFLOW TRACKING
# ==========================================================

def build_model(df):

    print("\n========== MODEL BUILDING STARTED ==========")

    X, y = prepare_data(df)

    print("Dataset Shape:", X.shape)
    print("\nTarget Distribution:")
    print(y.value_counts())

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    preprocessor = create_preprocessor(X_train)

    models = get_models()

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )

    comparison_results = []

    best_model = None
    best_model_name = None
    best_cv_accuracy = -1

    # ------------------------------------------------------
    # 7.1 TRAIN AND TRACK ALL CANDIDATE MODELS
    # ------------------------------------------------------

    print("\n========== MODEL TRAINING ==========")

    for model_id, (model_name, classifier) in enumerate(
        models.items(), start=1
    ):

        print(f"\nTraining: {model_name}")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", classifier)
            ]
        )

        with mlflow.start_run(run_name=model_name):

            # Cross-validation
            scores = cross_val_score(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring="accuracy",
                n_jobs=1
            )

            cv_accuracy = float(scores.mean())
            cv_std = float(scores.std())

            # Measure training time
            train_start = time.perf_counter()

            pipeline.fit(
                X_train,
                y_train
            )

            train_time = (
                time.perf_counter() - train_start
            )

            # Training predictions
            train_predictions = pipeline.predict(
                X_train
            )

            train_metrics = calculate_metrics(
                y_train,
                train_predictions
            )

            # Measure test prediction time
            test_start = time.perf_counter()

            test_predictions = pipeline.predict(
                X_test
            )

            test_time = (
                time.perf_counter() - test_start
            )

            test_metrics = calculate_metrics(
                y_test,
                test_predictions
            )

            # Serialized model size in bytes
            model_size = len(
                pickle.dumps(pipeline)
            )

            # --------------------------------------------------
            # LOG PARAMETERS
            # --------------------------------------------------

            mlflow.log_param(
                "model_name",
                model_name
            )

            mlflow.log_param(
                "model_id",
                model_id
            )

            mlflow.log_param(
                "scaler_id",
                1
            )

            mlflow.log_param(
                "scaler_name",
                "StandardScaler"
            )

            mlflow.log_param(
                "cv_folds",
                3
            )

            mlflow.log_param(
                "test_size",
                0.20
            )

            mlflow.log_param(
                "random_state",
                42
            )

            # --------------------------------------------------
            # LOG METRICS
            # --------------------------------------------------

            mlflow.log_metric(
                "train_accuracy",
                train_metrics["accuracy"]
            )

            mlflow.log_metric(
                "cv_accuracy",
                cv_accuracy
            )

            mlflow.log_metric(
                "cv_std",
                cv_std
            )

            mlflow.log_metric(
                "test_accuracy",
                test_metrics["accuracy"]
            )

            mlflow.log_metric(
                "test_precision",
                test_metrics["precision"]
            )

            mlflow.log_metric(
                "test_recall",
                test_metrics["recall"]
            )

            mlflow.log_metric(
                "test_f1_score",
                test_metrics["f1_score"]
            )

            mlflow.log_metric(
                "train_time",
                float(train_time)
            )

            mlflow.log_metric(
                "test_time",
                float(test_time)
            )

            mlflow.log_metric(
                "model_size",
                float(model_size)
            )

            # --------------------------------------------------
            # MODEL COMPARISON
            # --------------------------------------------------

            comparison_results.append(
                {
                    "model_id": model_id,
                    "Model": model_name,
                    "scaler_id": 1,
                    "train_accuracy": train_metrics["accuracy"],
                    "cv_accuracy": cv_accuracy,
                    "test_accuracy": test_metrics["accuracy"],
                    "test_precision": test_metrics["precision"],
                    "test_recall": test_metrics["recall"],
                    "test_f1_score": test_metrics["f1_score"],
                    "train_time": float(train_time),
                    "test_time": float(test_time),
                    "model_size": int(model_size)
                }
            )

            print(
                f"Training Accuracy: "
                f"{train_metrics['accuracy']:.4f}"
            )

            print(
                f"CV Accuracy: {cv_accuracy:.4f}"
            )

            print(
                f"Test Accuracy: "
                f"{test_metrics['accuracy']:.4f}"
            )

            print(
                f"Training Time: {train_time:.4f} seconds"
            )

            print(
                f"Test Time: {test_time:.4f} seconds"
            )

            print(
                f"Model Size: {model_size} bytes"
            )

            # Select best model using CV accuracy
            if cv_accuracy > best_cv_accuracy:

                best_cv_accuracy = cv_accuracy
                best_model_name = model_name
                best_model = pipeline

    # ------------------------------------------------------
    # 7.2 MODEL COMPARISON REPORT
    # ------------------------------------------------------

    comparison_df = pd.DataFrame(
        comparison_results
    ).sort_values(
        by="cv_accuracy",
        ascending=False
    )

    comparison_path = (
        REPORTS_DIR / "model_comparison.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False
    )

    print("\n========== MODEL COMPARISON ==========")
    print(comparison_df)

    print("\nSelected Champion:", best_model_name)

    # ------------------------------------------------------
    # 7.3 CHAMPION MODEL RUN
    # ------------------------------------------------------

    print("\n========== CHAMPION MODEL ==========")

    with mlflow.start_run(
        run_name="Champion_Model"
    ):

        # Refit champion on training data
        train_start = time.perf_counter()

        best_model.fit(
            X_train,
            y_train
        )

        champion_train_time = (
            time.perf_counter() - train_start
        )

        # Training evaluation
        train_predictions = best_model.predict(
            X_train
        )

        train_metrics = calculate_metrics(
            y_train,
            train_predictions
        )

        # Test evaluation
        test_start = time.perf_counter()

        test_predictions = best_model.predict(
            X_test
        )

        champion_test_time = (
            time.perf_counter() - test_start
        )

        test_metrics = calculate_metrics(
            y_test,
            test_predictions
        )

        champion_model_size = len(
            pickle.dumps(best_model)
        )

        # --------------------------------------------------
        # PRINT METRICS
        # --------------------------------------------------

        print("\nChampion Model:", best_model_name)

        print(
            "Training Accuracy:",
            train_metrics["accuracy"]
        )

        print(
            "CV Accuracy:",
            best_cv_accuracy
        )

        print(
            "Test Accuracy:",
            test_metrics["accuracy"]
        )

        print(
            "Test Precision:",
            test_metrics["precision"]
        )

        print(
            "Test Recall:",
            test_metrics["recall"]
        )

        print(
            "Test F1 Score:",
            test_metrics["f1_score"]
        )

        # --------------------------------------------------
        # LOG CHAMPION PARAMETERS
        # --------------------------------------------------

        champion_model_id = list(models.keys()).index(
            best_model_name
        ) + 1

        mlflow.log_param(
            "model_name",
            best_model_name
        )

        mlflow.log_param(
            "model_id",
            champion_model_id
        )

        mlflow.log_param(
            "scaler_id",
            1
        )

        mlflow.log_param(
            "scaler_name",
            "StandardScaler"
        )

        mlflow.log_param(
            "cv_folds",
            3
        )

        # --------------------------------------------------
        # LOG CHAMPION METRICS
        # --------------------------------------------------

        mlflow.log_metric(
            "train_accuracy",
            train_metrics["accuracy"]
        )

        mlflow.log_metric(
            "cv_accuracy",
            float(best_cv_accuracy)
        )

        mlflow.log_metric(
            "test_accuracy",
            test_metrics["accuracy"]
        )

        mlflow.log_metric(
            "test_precision",
            test_metrics["precision"]
        )

        mlflow.log_metric(
            "test_recall",
            test_metrics["recall"]
        )

        mlflow.log_metric(
            "test_f1_score",
            test_metrics["f1_score"]
        )

        mlflow.log_metric(
            "train_time",
            float(champion_train_time)
        )

        mlflow.log_metric(
            "test_time",
            float(champion_test_time)
        )

        mlflow.log_metric(
            "model_size",
            float(champion_model_size)
        )

        # --------------------------------------------------
        # CLASSIFICATION REPORT
        # --------------------------------------------------

        report = classification_report(
            y_test,
            test_predictions,
            output_dict=True,
            zero_division=0
        )

        report_path = (
            REPORTS_DIR / "evaluation_details.json"
        )

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=4
            )

        # --------------------------------------------------
        # CONFUSION MATRIX
        # --------------------------------------------------

        cm = confusion_matrix(
            y_test,
            test_predictions
        )

        cm_path = (
            REPORTS_DIR / "confusion_matrix.json"
        )

        with open(
            cm_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                cm.tolist(),
                file,
                indent=4
            )

        # --------------------------------------------------
        # SAVE METRICS JSON
        # --------------------------------------------------

        metrics = {
            "model_name": best_model_name,
            "train_accuracy": train_metrics["accuracy"],
            "cv_accuracy": float(best_cv_accuracy),
            "test_accuracy": test_metrics["accuracy"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_f1_score": test_metrics["f1_score"],
            "train_time": float(champion_train_time),
            "test_time": float(champion_test_time),
            "model_size": int(champion_model_size)
        }

        metrics_path = (
            REPORTS_DIR / "metrics.json"
        )

        with open(
            metrics_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metrics,
                file,
                indent=4
            )

        # --------------------------------------------------
        # SAVE MODEL FEATURES
        # --------------------------------------------------

        input_features = X.columns.tolist()

        features_path = (
            MODELS_DIR / "input_features.json"
        )

        with open(
            features_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                input_features,
                file,
                indent=4
            )

        # --------------------------------------------------
        # SAVE TRAINED MODEL
        # --------------------------------------------------

        model_path = (
            MODELS_DIR / "model.pkl"
        )

        joblib.dump(
            best_model,
            model_path
        )

        # --------------------------------------------------
        # LOG MODEL TO MLFLOW
        # --------------------------------------------------

        input_example = X_train.head(5)

        signature = infer_signature(
            input_example,
            best_model.predict(input_example)
        )

        mlflow.sklearn.log_model(
            sk_model=best_model,
            artifact_path="model",
            signature=signature,
            input_example=input_example
        )

        # --------------------------------------------------
        # LOG REPORT ARTIFACTS
        # --------------------------------------------------

        mlflow.log_artifact(str(metrics_path))
        mlflow.log_artifact(str(report_path))
        mlflow.log_artifact(str(cm_path))
        mlflow.log_artifact(str(comparison_path))

    # ------------------------------------------------------
    # 7.4 SAVE MODEL SELECTION
    # ------------------------------------------------------

    selection = {
        "champion_model": best_model_name,
        "train_accuracy": train_metrics["accuracy"],
        "cv_accuracy": float(best_cv_accuracy),
        "test_accuracy": test_metrics["accuracy"]
    }

    selection_path = (
        REPORTS_DIR / "model_selection.json"
    )

    with open(
        selection_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            selection,
            file,
            indent=4
        )

    print("\n========== MODEL BUILDING COMPLETED ==========")

    print("Champion Model:", best_model_name)
    print("Model Saved:", model_path)
    print("Metrics Saved:", metrics_path)
    print("MLflow Database:", MLFLOW_DB_PATH)

    return best_model

# ==========================================================
# 8. MAIN EXECUTION
# ==========================================================

if __name__ == "__main__":

    print("\nLoading Dataset...")

    df = load_data()

    print("\nPreprocessing Dataset...")

    df = preprocess_data(df)

    print("\nFeature Engineering...")

    df = create_features(df)

    print("\nStarting Model Building...")

    build_model(df)