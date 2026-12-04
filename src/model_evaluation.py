
from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def evaluate_model(df):
    """Evaluate the saved Airline Satisfaction ML model."""

    df = df.copy()

    target = "Satisfaction"

    if target not in df.columns:
        raise ValueError("Satisfaction column not found.")

    # Separate features and target
    X = df.drop(columns=[target])
    y = df[target]

    # Remove ID-like columns
    id_columns = [
        col for col in X.columns
        if col.strip().lower() in ["id", "unnamed: 0", "index"]
    ]
    X = X.drop(columns=id_columns, errors="ignore")

    # Match model-building feature selection
    X = X.dropna(axis=1, how="all")

    constant_columns = [
        col for col in X.columns
        if X[col].nunique(dropna=True) <= 1
    ]
    X = X.drop(columns=constant_columns)

    # Same train/test split used during model building
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Load saved model
    model_path = PROJECT_ROOT / "models" / "model.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            "Model not found. Run model_building.py first."
        )

    model = joblib.load(model_path)

    # Predictions
    y_pred = model.predict(X_test)

    # Calculate metrics
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_weighted": float(
            precision_score(
                y_test, y_pred,
                average="weighted",
                zero_division=0
            )
        ),
        "recall_weighted": float(
            recall_score(
                y_test, y_pred,
                average="weighted",
                zero_division=0
            )
        ),
        "f1_weighted": float(
            f1_score(
                y_test, y_pred,
                average="weighted",
                zero_division=0
            )
        )
    }

    # Classification report
    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    # Create reports folder
    reports_dir = PROJECT_ROOT / "reports"
    plots_dir = reports_dir / "plots"

    reports_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Save metrics
    with open(
        reports_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    # Save classification report
    with open(
        reports_dir / "evaluation_details.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=model.classes_
    )

    display.plot(cmap="Blues", values_format="d")
    plt.title("Airline Satisfaction - Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        plots_dir / "confusion_matrix.png",
        dpi=150
    )
    plt.close()

    print("\nModel Evaluation Completed!")
    print("---------------------------")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test, y_pred, zero_division=0
    ))

    print("\nEvaluation results saved in reports/")

    return metrics


if __name__ == "__main__":
    from data_ingestion import load_data
    from data_preprocessing import preprocess_data
    from feature_engineering import create_features

    df = load_data()
    df = preprocess_data(df)
    df = create_features(df)

    evaluate_model(df)
