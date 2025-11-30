"""Model training and evaluation for stock selection."""

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb

from .config import MODEL_CONFIGS, RANDOM_STATE

logger = logging.getLogger(__name__)


class StockModel:
    """
    Wrapper class for stock selection models.

    Supports both classification (predict outperformance) and regression (predict returns).
    """

    def __init__(self, model_type: str = "xgboost", task: str = "classification"):
        """
        Initialize model.

        Args:
            model_type: Type of model ('logistic', 'ridge', 'xgboost', 'lightgbm', 'rf')
            task: 'classification' or 'regression'
        """
        self.model_type = model_type
        self.task = task
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None

        # Initialize the underlying model
        self._init_model()

    def _init_model(self):
        """Initialize the underlying sklearn/xgboost/lightgbm model."""
        config = MODEL_CONFIGS.get(self.model_type, {})

        if self.model_type == "logistic":
            if self.task != "classification":
                raise ValueError("Logistic regression only supports classification")
            self.model = LogisticRegression(**config)

        elif self.model_type == "ridge":
            if self.task != "regression":
                raise ValueError("Ridge regression only supports regression")
            self.model = Ridge(**config)

        elif self.model_type == "xgboost":
            if self.task == "classification":
                self.model = xgb.XGBClassifier(**config)
            else:
                self.model = xgb.XGBRegressor(**config)

        elif self.model_type == "lightgbm":
            if self.task == "classification":
                self.model = lgb.LGBMClassifier(**config)
            else:
                self.model = lgb.LGBMRegressor(**config)

        elif self.model_type == "rf":
            if self.task == "classification":
                config_rf = {k: v for k, v in config.items() if k != "eval_metric"}
                self.model = RandomForestClassifier(**config_rf)
            else:
                config_rf = {k: v for k, v in config.items() if k != "eval_metric"}
                self.model = RandomForestRegressor(**config_rf)

        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """
        Train the model.

        Args:
            X_train: Training features
            y_train: Training labels
        """
        # Store feature names
        self.feature_names = X_train.columns.tolist()

        # Handle missing values (simple imputation with median)
        X_train_filled = X_train.fillna(X_train.median())

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train_filled)

        # Train model
        logger.info(f"Training {self.model_type} model for {self.task}")
        self.model.fit(X_train_scaled, y_train)

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        """
        Make predictions.

        Args:
            X_test: Test features

        Returns:
            Predictions array
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")

        # Align features with training
        X_test = X_test[self.feature_names]

        # Fill missing values and scale
        X_test_filled = X_test.fillna(X_test.median())
        X_test_scaled = self.scaler.transform(X_test_filled)

        # Make predictions
        return self.model.predict(X_test_scaled)

    def predict_proba(self, X_test: pd.DataFrame) -> np.ndarray:
        """
        Predict probabilities (classification only).

        Args:
            X_test: Test features

        Returns:
            Probability array (N x num_classes)
        """
        if self.task != "classification":
            raise ValueError("predict_proba only available for classification tasks")

        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")

        # Align features
        X_test = X_test[self.feature_names]

        # Fill missing and scale
        X_test_filled = X_test.fillna(X_test.median())
        X_test_scaled = self.scaler.transform(X_test_filled)

        # Return probabilities
        return self.model.predict_proba(X_test_scaled)

    def get_feature_importance(self) -> pd.Series:
        """
        Get feature importance.

        Returns:
            Series with feature importances
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        # For linear models, use absolute coefficients as importance
        if self.model_type in ["logistic", "ridge"]:
            if hasattr(self.model, "coef_"):
                if self.model.coef_.ndim > 1:
                    # Multi-class: take mean absolute value across classes
                    importance = np.abs(self.model.coef_).mean(axis=0)
                else:
                    importance = np.abs(self.model.coef_)

                return pd.Series(importance, index=self.feature_names).sort_values(ascending=False)

        # For tree-based models
        if hasattr(self.model, "feature_importances_"):
            return pd.Series(
                self.model.feature_importances_,
                index=self.feature_names
            ).sort_values(ascending=False)

        raise ValueError(f"Feature importance not available for {self.model_type}")

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """
        Evaluate model performance.

        Args:
            X_test: Test features
            y_test: Test labels

        Returns:
            Dictionary with evaluation metrics
        """
        predictions = self.predict(X_test)

        if self.task == "classification":
            # Classification metrics
            metrics = {
                "accuracy": accuracy_score(y_test, predictions),
                "precision": precision_score(y_test, predictions, zero_division=0),
                "recall": recall_score(y_test, predictions, zero_division=0),
                "f1": f1_score(y_test, predictions, zero_division=0),
            }

            # Add probabilities-based metrics if available
            if hasattr(self.model, "predict_proba"):
                proba = self.predict_proba(X_test)
                # Could add AUC-ROC here if needed
                metrics["proba_available"] = True
            else:
                metrics["proba_available"] = False

        else:
            # Regression metrics
            metrics = {
                "mse": mean_squared_error(y_test, predictions),
                "rmse": np.sqrt(mean_squared_error(y_test, predictions)),
                "mae": mean_absolute_error(y_test, predictions),
                "r2": r2_score(y_test, predictions),
            }

        return metrics


# Placeholder for tree-based models (will be added in Step 11)
