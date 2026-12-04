
import pandas as pd
import pytest

from src.data_preprocessing import preprocess_data
from src.feature_engineering import create_features


def test_preprocessing_removes_duplicates():
    df = pd.DataFrame({
        "Satisfaction": ["Satisfied", "Satisfied"],
        "Age": [25, 25]
    })

    cleaned_df = preprocess_data(df)

    assert len(cleaned_df) == 1


def test_preprocessing_requires_target():
    df = pd.DataFrame({
        "Age": [25, 30]
    })

    with pytest.raises(ValueError):
        preprocess_data(df)


def test_feature_engineering_creates_service_score():
    df = pd.DataFrame({
        "In-flight Wifi Service": [5],
        "Ease of Online Booking": [4],
        "Seat Comfort": [3],
        "Food and Drink": [4]
    })

    result = create_features(df)

    assert "Service_Score" in result.columns
    assert result["Service_Score"].iloc[0] == 16
