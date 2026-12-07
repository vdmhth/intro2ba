"""Shared preprocessing and classifier training for modeling and evaluation."""

from collections.abc import Mapping

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from ..features.transactions import CATEGORICAL_FEATURES, FEATURE_SETS


def train_model(
    X_train: pd.DataFrame,
    y_train,
    *,
    model: str = "logistic",
    imbalance: str = "none",
    model_params: Mapping | None = None,
    sampling_strategy: str | float = "auto",
    smote_k_neighbors: int = 5,
    random_state: int = 42,
) -> Pipeline:
    """Fit a pipeline on engineered training features and binary fraud labels.

    Use a subset of the documented feature columns. The returned pipeline
    accepts the same named columns at prediction time and returns probabilities
    in class order [0, 1]. Sampling only runs during fitting.
    """
    if model not in {"logistic", "random_forest", "lightgbm"}:
        raise ValueError(f"Unsupported model: {model}")
    if imbalance not in {"none", "weight", "undersample", "smote"}:
        raise ValueError(f"Unsupported imbalance strategy: {imbalance}")
    if not X_train.columns.is_unique:
        raise ValueError("Training feature names must be unique")
    invalid = set(X_train.columns).difference(FEATURE_SETS["full_amount_history"])
    if invalid:
        raise ValueError(f"Unsupported feature columns: {', '.join(sorted(map(str, invalid)))}")
    labels = pd.Series(y_train)
    if len(labels) != len(X_train) or labels.isna().any() or set(labels.unique()) != {0, 1}:
        raise ValueError("Provide one binary label per training row, with both classes present")
    if isinstance(y_train, pd.Series) and not X_train.index.equals(y_train.index):
        raise ValueError("Training features and labels must have the same row index")

    numeric = [name for name in X_train if name not in CATEGORICAL_FEATURES]
    categorical = [name for name in X_train if name in CATEGORICAL_FEATURES]
    if not numeric and not categorical:
        raise ValueError("Provide at least one feature")

    numeric_steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if model == "logistic" or imbalance == "smote":
        numeric_steps.append(("scale", StandardScaler()))
    prepare = ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), numeric),
            (
                "categorical",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-2,
                    encoded_missing_value=-1,
                ),
                categorical,
            ),
        ]
    )
    categorical_indices = list(range(len(numeric), len(numeric) + len(categorical)))
    encode = ColumnTransformer(
        [
            ("numeric", "passthrough", list(range(len(numeric)))),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_indices,
            ),
        ]
    ).set_output(transform="pandas")

    params = {"random_state": random_state}
    if model_params:
        if {"class_weight", "scale_pos_weight", "is_unbalance"}.intersection(model_params):
            raise ValueError("Set class weighting through the imbalance argument")
        params.update(model_params)
    if imbalance == "weight":
        params["class_weight"] = "balanced"
    if model == "logistic":
        params.setdefault("max_iter", 500)
        classifier = LogisticRegression(**params)
    elif model == "random_forest":
        classifier = RandomForestClassifier(**params)
    else:
        from lightgbm import LGBMClassifier

        params.setdefault("verbosity", -1)
        classifier = LGBMClassifier(**params)

    steps = [("prepare", prepare), ("encode", encode), ("classifier", classifier)]
    if imbalance in {"undersample", "smote"}:
        from imblearn.over_sampling import SMOTE, SMOTEN, SMOTENC
        from imblearn.pipeline import Pipeline as SamplingPipeline
        from imblearn.under_sampling import RandomUnderSampler

        sampler_params = {"sampling_strategy": sampling_strategy, "random_state": random_state}
        if imbalance == "undersample":
            sampler = RandomUnderSampler(**sampler_params)
        else:
            sampler_params["k_neighbors"] = smote_k_neighbors
            if not categorical:
                sampler = SMOTE(**sampler_params)
            elif not numeric:
                sampler = SMOTEN(**sampler_params)
            else:
                sampler = SMOTENC(categorical_features=categorical_indices, **sampler_params)
        steps.insert(1, ("sampler", sampler))
        return SamplingPipeline(steps).fit(X_train, labels)
    return Pipeline(steps).fit(X_train, labels)
