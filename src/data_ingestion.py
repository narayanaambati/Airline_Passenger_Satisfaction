
from pathlib import Path
import pandas as pd


def load_data():
    """Load the raw Airline Passenger Satisfaction dataset."""

    project_root = Path(__file__).resolve().parents[1]

    data_path = (
        project_root
        / "data"
        / "raw"
        / "airline_passenger_satisfaction.csv"
    )

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}"
        )

    df = pd.read_csv(data_path)

    if df.empty:
        raise ValueError("Dataset is empty.")

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    return df


if __name__ == "__main__":
    data = load_data()
    print(data.head())
