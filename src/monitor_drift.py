
from pathlib import Path
import json
import pandas as pd

from scipy.stats import ks_2samp


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def monitor_data_drift(reference_path, current_path):
    """Detect numeric feature drift using the KS test."""

    reference_path = Path(reference_path)
    current_path = Path(current_path)

    if not reference_path.exists():
        raise FileNotFoundError(
            f"Reference data not found: {reference_path}"
        )

    if not current_path.exists():
        raise FileNotFoundError(
            f"Current data not found: {current_path}"
        )

    reference_df = pd.read_csv(reference_path)
    current_df = pd.read_csv(current_path)

    results = []

    # Check numeric columns available in both datasets
    numeric_columns = reference_df.select_dtypes(
        include=["number"]
    ).columns.intersection(
        current_df.select_dtypes(include=["number"]).columns
    )

    for column in numeric_columns:

        reference_values = reference_df[column].dropna()
        current_values = current_df[column].dropna()

        if len(reference_values) < 2 or len(current_values) < 2:
            continue

        statistic, p_value = ks_2samp(
            reference_values,
            current_values
        )

        drift_detected = bool(p_value < 0.05)

        results.append({
            "feature": column,
            "ks_statistic": float(statistic),
            "p_value": float(p_value),
            "drift_detected": drift_detected
        })

    # Overall drift status
    drift_count = sum(
        result["drift_detected"] for result in results
    )

    overall_status = (
        "DRIFT_DETECTED" if drift_count > 0
        else "NO_DRIFT_DETECTED"
    )

    output = {
        "overall_status": overall_status,
        "features_checked": len(results),
        "features_with_drift": drift_count,
        "results": results
    }

    monitoring_dir = PROJECT_ROOT / "data" / "monitoring"
    monitoring_dir.mkdir(parents=True, exist_ok=True)

    output_path = monitoring_dir / "drift_report.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("Data drift monitoring completed!")
    print("Overall Status:", overall_status)
    print("Features Checked:", len(results))
    print("Features With Drift:", drift_count)
    print("Report saved:", output_path)

    return output


if __name__ == "__main__":

    reference_data = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "airline_passenger_satisfaction.csv"
    )

    current_data = (
        PROJECT_ROOT
        / "data"
        / "monitoring"
        / "current_data.csv"
    )

    monitor_data_drift(
        reference_data,
        current_data
    )
