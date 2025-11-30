"""Tests for model training and evaluation."""

import numpy as np
import pandas as pd
import pytest

from stockpicker.models import StockModel


@pytest.fixture
def sample_data():
    """Create sample training data."""
    np.random.seed(42)

    n_samples = 100
    n_features = 10

    X = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=[f"feature_{i}" for i in range(n_features)]
    )

    # Classification labels
    y_class = pd.Series(np.random.randint(0, 2, n_samples))

    # Regression labels
    y_reg = pd.Series(np.random.randn(n_samples))

    return X, y_class, y_reg


def test_logistic_model_training(sample_data):
    """Test logistic regression model training."""
    X, y_class, _ = sample_data

    model = StockModel(model_type="logistic", task="classification")
    model.train(X, y_class)

    # Check that model is trained
    assert model.model is not None
    assert model.feature_names == X.columns.tolist()


def test_logistic_model_prediction(sample_data):
    """Test logistic regression predictions."""
    X, y_class, _ = sample_data

    model = StockModel(model_type="logistic", task="classification")
    model.train(X, y_class)

    predictions = model.predict(X)

    assert len(predictions) == len(X)
    assert all(p in [0, 1] for p in predictions)


def test_logistic_model_predict_proba(sample_data):
    """Test logistic regression probability predictions."""
    X, y_class, _ = sample_data

    model = StockModel(model_type="logistic", task="classification")
    model.train(X, y_class)

    proba = model.predict_proba(X)

    assert proba.shape == (len(X), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_ridge_model_training(sample_data):
    """Test ridge regression model training."""
    X, _, y_reg = sample_data

    model = StockModel(model_type="ridge", task="regression")
    model.train(X, y_reg)

    assert model.model is not None


def test_ridge_model_prediction(sample_data):
    """Test ridge regression predictions."""
    X, _, y_reg = sample_data

    model = StockModel(model_type="ridge", task="regression")
    model.train(X, y_reg)

    predictions = model.predict(X)

    assert len(predictions) == len(X)
    assert all(isinstance(p, (int, float, np.number)) for p in predictions)


def test_xgboost_model_training(sample_data):
    """Test XGBoost model training."""
    X, y_class, _ = sample_data

    model = StockModel(model_type="xgboost", task="classification")
    model.train(X, y_class)

    assert model.model is not None


def test_model_evaluation_classification(sample_data):
    """Test model evaluation for classification."""
    X, y_class, _ = sample_data

    model = StockModel(model_type="logistic", task="classification")
    model.train(X, y_class)

    metrics = model.evaluate(X, y_class)

    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1" in metrics

    # Metrics should be between 0 and 1
    assert 0 <= metrics["accuracy"] <= 1


def test_model_evaluation_regression(sample_data):
    """Test model evaluation for regression."""
    X, _, y_reg = sample_data

    model = StockModel(model_type="ridge", task="regression")
    model.train(X, y_reg)

    metrics = model.evaluate(X, y_reg)

    assert "mse" in metrics
    assert "rmse" in metrics
    assert "mae" in metrics
    assert "r2" in metrics


def test_feature_importance_linear(sample_data):
    """Test feature importance for linear models."""
    X, y_class, _ = sample_data

    model = StockModel(model_type="logistic", task="classification")
    model.train(X, y_class)

    importance = model.get_feature_importance()

    assert len(importance) == len(X.columns)
    assert all(importance >= 0)  # Absolute values


def test_model_handles_missing_values(sample_data):
    """Test that models handle missing values."""
    X, y_class, _ = sample_data

    # Add some missing values
    X_missing = X.copy()
    X_missing.iloc[0, 0] = np.nan
    X_missing.iloc[5, 3] = np.nan

    model = StockModel(model_type="logistic", task="classification")
    model.train(X_missing, y_class)

    # Should not raise error
    predictions = model.predict(X_missing)
    assert len(predictions) == len(X_missing)
