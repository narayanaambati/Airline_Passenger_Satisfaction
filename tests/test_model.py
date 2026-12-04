
import numpy as np

from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


def test_model_training():
    """Check whether the model trains successfully."""

    X, y = make_classification(
        n_samples=100,
        n_features=5,
        random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=10,
        random_state=42
    )

    model.fit(X, y)

    assert hasattr(model, "predict")


def test_model_prediction_shape():
    """Check whether model predictions have correct shape."""

    X, y = make_classification(
        n_samples=100,
        n_features=5,
        random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=10,
        random_state=42
    )

    model.fit(X, y)

    predictions = model.predict(X)

    assert predictions.shape == (100,)


def test_model_accuracy_range():
    """Check that model accuracy is within valid range."""

    X, y = make_classification(
        n_samples=100,
        n_features=5,
        random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=10,
        random_state=42
    )

    model.fit(X, y)

    predictions = model.predict(X)
    accuracy = accuracy_score(y, predictions)

    assert 0.0 <= accuracy <= 1.0
