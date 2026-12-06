from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class ChurnResult:
    model: Any
    metrics: dict[str, float]
    predictions: pd.DataFrame
    feature_importance: pd.DataFrame


def train_baseline(
    data: pd.DataFrame,
    target: str = "churn",
    threshold: float = 0.5,
    test_size: float = 0.25,
    random_state: int = 42,
) -> ChurnResult:
    """Train a logistic-regression baseline and return held-out predictions."""
    if target not in data.columns:
        raise ValueError(f"Target column '{target}' is missing")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be strictly between 0 and 1")
    if not 0.1 <= test_size <= 0.5:
        raise ValueError("test_size must be between 0.1 and 0.5")

    y = data[target]
    if y.nunique() != 2:
        raise ValueError("target must contain exactly two classes")

    X = data.drop(columns=[target])
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = [column for column in X.columns if column not in numeric]
    if not numeric and not categorical:
        raise ValueError("No feature columns found")

    numeric_pipeline = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
        ]
    )
    model = Pipeline(
        [
            ("preprocessing", preprocessing),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    predicted = (probabilities >= threshold).astype(int)

    metrics = {
        "precision": float(precision_score(y_test, predicted, zero_division=0)),
        "recall": float(recall_score(y_test, predicted, zero_division=0)),
        "f1": float(f1_score(y_test, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "threshold": float(threshold),
        "test_rows": float(len(y_test)),
        "positive_rate": float(y_test.mean()),
    }
    predictions = pd.DataFrame(
        {
            "actual_churn": y_test.to_numpy(),
            "churn_probability": probabilities,
            "predicted_churn": predicted,
        },
        index=y_test.index,
    ).sort_index()


    # Extract transformed feature names and logistic regression coefficients.
    preprocessing = model.named_steps["preprocessing"]
    classifier = model.named_steps["classifier"]

    feature_names = preprocessing.get_feature_names_out()
    coefficients = classifier.coef_[0]

    feature_importance = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coefficients,
            "importance": abs(coefficients),
            "direction": [
                "increases_churn" if value > 0 else "decreases_churn"
                for value in coefficients
            ],
        }
    ).sort_values("importance", ascending=False).reset_index(drop=True)

    return ChurnResult(
        model=model,
        metrics=metrics,
        predictions=predictions,
        feature_importance=feature_importance,
    )
