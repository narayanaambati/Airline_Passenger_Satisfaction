
import pandas as pd

from src.monitor_drift import monitor_data_drift


def test_monitoring_detects_drift(tmp_path):
    """Check whether drift monitoring generates a report."""

    # Reference dataset
    reference_df = pd.DataFrame({
        "Age": [20, 21, 22, 23, 24, 25, 26, 27],
        "Flight_Distance": [
            100, 110, 120, 130, 140, 150, 160, 170
        ]
    })

    # Current dataset with changed Age distribution
    current_df = pd.DataFrame({
        "Age": [80, 81, 82, 83, 84, 85, 86, 87],
        "Flight_Distance": [
            100, 110, 120, 130, 140, 150, 160, 170
        ]
    })

    reference_path = tmp_path / "reference.csv"
    current_path = tmp_path / "current.csv"

    reference_df.to_csv(reference_path, index=False)
    current_df.to_csv(current_path, index=False)

    report = monitor_data_drift(
        reference_path,
        current_path
    )

    assert report["features_checked"] > 0
    assert report["overall_status"] == "DRIFT_DETECTED"


def test_monitoring_missing_file(tmp_path):
    """Check missing input file handling."""

    reference_path = tmp_path / "missing_reference.csv"
    current_path = tmp_path / "missing_current.csv"

    try:
        monitor_data_drift(reference_path, current_path)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Expected FileNotFoundError")
