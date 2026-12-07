"""Fit a CatBoost pipeline that accepts the project's engineered features."""

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from ..features.transactions import CATEGORICAL_FEATURES


def prepare_catboost_frame(features, *, columns, categorical):
    frame = features.loc[:, list(columns)].copy()
    for name in categorical:
        frame[name] = frame[name].astype("string").fillna("__missing__").astype(object)
    return frame


def fit_catboost(features, labels, *, settings, threads=4):
    from catboost import CatBoostClassifier

    categorical = tuple(name for name in features if name in CATEGORICAL_FEATURES)
    prepare = FunctionTransformer(
        prepare_catboost_frame,
        kw_args={"columns": tuple(features.columns), "categorical": categorical},
    )
    classifier = CatBoostClassifier(
        **settings,
        cat_features=list(categorical),
        has_time=True,
        thread_count=threads,
        random_seed=42,
        allow_writing_files=False,
        verbose=False,
    )
    return Pipeline([("prepare", prepare), ("classifier", classifier)]).fit(features, labels)
