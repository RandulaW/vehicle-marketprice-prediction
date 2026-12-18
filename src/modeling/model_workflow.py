"""Shared model definitions, chronological splits, and fitted pipeline helpers."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline, make_pipeline as sklearn_make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed" / "vehicle_market_model_data.csv"
MARKET_DATA_PATH = ROOT / "data" / "processed" / "market_context_monthly.csv"
MODEL_DIR = ROOT / "outputs" / "models"
FINAL_MODEL_PATH = MODEL_DIR / "selected_vehicle_price_model.joblib"
EVALUATION_MODEL_PATH = MODEL_DIR / "selected_vehicle_price_test_model.joblib"
TARGET = "price_lkr"
NUMERIC_FEATURES = ["vehicle_age_years", "engine_cc", "mileage_km"]
MARKET_RATE_FEATURE = "usd_lkr_monthly_average"
VEHICLE_CATEGORICAL = ["make", "model", "transmission", "fuel_type", "condition"]
OTHER_CATEGORICAL = ["transmission", "fuel_type", "condition"]
MODEL_CATEGORICAL = ["make_model", *OTHER_CATEGORICAL]
CATBOOST_SEPARATE_CATEGORICAL = ["make", "model", *OTHER_CATEGORICAL]
VEHICLE_ONLY = "A: vehicle-only"
VEHICLE_AND_RATE = "B: vehicle + USD/LKR"
FEATURE_CONFIGURATIONS = [VEHICLE_ONLY, VEHICLE_AND_RATE]
SELECTED_MODEL = "Random Forest (make-model target encoding)"
SELECTED_CONFIGURATION = VEHICLE_AND_RATE
TARGET_ENCODED_RF = "Random Forest (make-model target encoding)"
CV_FOLDS = 5
RANDOM_STATE = 42
MIN_MAKE_MODEL_BACKGROUND = 20


def add_make_model(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    make = result["make"].fillna("missing").astype(str).str.strip().str.casefold()
    model = result["model"].fillna("missing").astype(str).str.strip().str.casefold()
    result["make_model"] = make + " | " + model
    return result


def split_dataset1(data: pd.DataFrame):
    earlier = data.loc[data["market_period"] == "earlier"].copy()
    dates = np.sort(earlier["listing_date"].dt.strftime("%Y-%m-%d").dropna().unique())
    if len(dates) < 2:
        raise ValueError("Dataset 1 needs at least two distinct listing dates.")
    split_index = max(1, min(len(dates) - 1, int(len(dates) * 0.8)))
    cutoff = dates[split_index]
    listing_days = earlier["listing_date"].dt.strftime("%Y-%m-%d")
    training = earlier.loc[listing_days < cutoff].copy()
    validation = earlier.loc[listing_days >= cutoff].copy()
    return training, validation, cutoff


def split_dataset2(data: pd.DataFrame):
    later = data.loc[data["market_period"] == "later"].copy()
    dates = np.sort(later["listing_date"].dt.strftime("%Y-%m-%d").dropna().unique())
    if len(dates) < 2:
        raise ValueError("Dataset 2 needs at least two distinct listing dates.")
    split_index = max(1, min(len(dates) - 1, int(len(dates) * 0.8)))
    cutoff = dates[split_index]
    listing_days = later["listing_date"].dt.strftime("%Y-%m-%d")
    early = later.loc[listing_days < cutoff].copy()
    test = later.loc[listing_days >= cutoff].copy()
    return early, test, cutoff


def split_development_folds(data: pd.DataFrame):
    """Yield expanding-window folds over distinct dates in the development data."""
    dates = data["listing_date"].dt.strftime("%Y-%m-%d")
    unique_dates = np.sort(dates.dropna().unique())
    if len(unique_dates) <= CV_FOLDS:
        raise ValueError(f"Need more than {CV_FOLDS} dates for forward-chaining CV.")
    fold_size = len(unique_dates) // (CV_FOLDS + 1)
    first_test = len(unique_dates) - CV_FOLDS * fold_size
    for fold in range(CV_FOLDS):
        test_start = first_test + fold * fold_size
        test_end = len(unique_dates) if fold == CV_FOLDS - 1 else test_start + fold_size
        training_dates = unique_dates[:test_start]
        evaluation_dates = unique_dates[test_start:test_end]
        training_mask = dates.isin(training_dates)
        evaluation_mask = dates.isin(evaluation_dates)
        yield (
            fold + 1,
            data.loc[training_mask].copy(),
            data.loc[evaluation_mask].copy(),
        )


def estimators() -> list[tuple[str, str, object, bool, str]]:
    """Return the candidate model, encoder approach, and target transform."""
    return [
        ("Linear Regression", "one-hot", LinearRegression(), True, "identity"),
        ("Ridge Regression", "one-hot", Ridge(alpha=10.0), True, "identity"),
        ("Log-target Linear Regression", "one-hot", LinearRegression(), True, "log"),
        ("Log-target Ridge Regression", "one-hot", Ridge(alpha=10.0), True, "log"),
        (
            "Random Forest",
            "one-hot",
            RandomForestRegressor(
                n_estimators=200, min_samples_leaf=2, max_features="sqrt",
                random_state=RANDOM_STATE, n_jobs=1,
            ),
            False,
            "identity",
        ),
        (
            "XGBoost depth 8",
            "one-hot",
            XGBRegressor(
                n_estimators=300, max_depth=8, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                tree_method="hist", random_state=RANDOM_STATE,
                n_jobs=1, verbosity=0,
            ),
            False,
            "identity",
        ),
        (
            "XGBoost depth 8 (make-model target encoding)",
            "target-encoded",
            XGBRegressor(
                n_estimators=300, max_depth=8, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                tree_method="hist", random_state=RANDOM_STATE,
                n_jobs=1, verbosity=0,
            ),
            False,
            "identity",
        ),
        (
            TARGET_ENCODED_RF,
            "target-encoded",
            RandomForestRegressor(
                n_estimators=200, min_samples_leaf=2, max_features="sqrt",
                random_state=RANDOM_STATE, n_jobs=1,
            ),
            False,
            "identity",
        ),
        ("CatBoost make-model", "catboost", None, False, "identity"),
        ("CatBoost separate make/model", "catboost-separate", None, False, "identity"),
    ]


def model_approach(model_name: str) -> str:
    return next(item[1] for item in estimators() if item[0] == model_name)


def shap_matrix(transformed):
    """Densify sparse input without changing valid zero-valued features."""
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    return transformed


def model_features(configuration: str, approach: str) -> tuple[list[str], list[str]]:
    numeric = list(NUMERIC_FEATURES)
    if configuration == VEHICLE_AND_RATE:
        numeric.append(MARKET_RATE_FEATURE)
    if approach == "one-hot":
        categories = VEHICLE_CATEGORICAL
    elif approach == "catboost-separate":
        categories = CATBOOST_SEPARATE_CATEGORICAL
    else:
        categories = MODEL_CATEGORICAL
    return numeric, list(categories)


def make_pipeline(
    model_name: str,
    configuration: str,
    estimator_parameters: dict | None = None,
) -> Pipeline:
    """Build one pipeline so preprocessing is learned from each training split."""
    spec = next(item for item in estimators() if item[0] == model_name)
    _, approach, estimator, scale_numeric, target_transform = spec
    numeric, categories = model_features(configuration, approach)
    if estimator_parameters:
        tunable_estimator = (
            estimator.regressor
            if isinstance(estimator, TransformedTargetRegressor)
            else estimator
        )
        tunable_estimator.set_params(**estimator_parameters)

    # Impute numeric gaps; scale only for linear models that need it.
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    transformers = [("numeric", Pipeline(numeric_steps), numeric)]

    # Encode categories inside the pipeline to avoid learning from evaluation rows.
    if approach == "one-hot":
        category_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categorical", category_pipeline, categories))
    elif approach == "target-encoded":
        # Target-encode make_model; retain one-hot encoding for other categories.
        other_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])
        pair_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", TargetEncoder(
                target_type="continuous",
                smooth="auto",
                cv=KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
            )),
        ])
        transformers.extend([
            ("make_model_target", pair_pipeline, ["make_model"]),
            ("other_categories", other_pipeline, OTHER_CATEGORICAL),
        ])
    else:
        raise ValueError(f"{model_name} uses native categorical fitting, not a sklearn pipeline.")

    if target_transform == "log":
        estimator = TransformedTargetRegressor(
            regressor=estimator, func=np.log1p, inverse_func=np.expm1
        )
    # The final estimator and transformations are fitted together on each split.
    return Pipeline([
        ("preprocessing", ColumnTransformer(transformers, n_jobs=1)),
        ("regression", estimator),
    ])


def catboost_model(estimator_parameters: dict | None = None):
    try:
        from catboost import CatBoostRegressor
    except ImportError as error:
        raise RuntimeError("Install requirements.txt to run the CatBoost comparison.") from error
    parameters = {
        "iterations": 600,
        "depth": 8,
        "learning_rate": 0.05,
        "loss_function": "RMSE",
        "l2_leaf_reg": 3.0,
        "random_seed": RANDOM_STATE,
        "thread_count": 1,
        "verbose": False,
        "allow_writing_files": False,
    }
    parameters.update(estimator_parameters or {})
    return CatBoostRegressor(**parameters)


def catboost_data(
    data: pd.DataFrame, configuration: str, approach: str = "catboost"
) -> pd.DataFrame:
    """Prepare CatBoost inputs, keeping categories native and naming missing values."""
    numeric, categories = model_features(configuration, approach)
    result = data[numeric + categories].copy()
    for column in categories:
        result[column] = result[column].fillna("missing").astype(str)
    return result


def fit_model(
    model_name: str,
    configuration: str,
    training: pd.DataFrame,
    estimator_parameters: dict | None = None,
):
    spec = next(item for item in estimators() if item[0] == model_name)
    approach = spec[1]
    if approach.startswith("catboost"):
        model = catboost_model(estimator_parameters)
        features = catboost_data(training, configuration, approach)
        _, categories = model_features(configuration, approach)
        model.fit(features, training[TARGET], cat_features=categories)
        return model
    numeric, categories = model_features(configuration, approach)
    columns = numeric + categories
    model = make_pipeline(model_name, configuration, estimator_parameters)
    model.fit(training[columns], training[TARGET])
    return model


def predict_model(model_name: str, configuration: str, model, data: pd.DataFrame) -> np.ndarray:
    approach = next(item[1] for item in estimators() if item[0] == model_name)
    if approach.startswith("catboost"):
        return np.asarray(
            model.predict(catboost_data(data, configuration, approach)), dtype=float
        )
    numeric, categories = model_features(configuration, approach)
    return np.asarray(model.predict(data[numeric + categories]), dtype=float)


def selected_features(data: pd.DataFrame) -> pd.DataFrame:
    """Return selected-model inputs while preserving the source listing index."""
    return add_make_model(data)


def fit_selected_model(training: pd.DataFrame):
    return fit_model(
        SELECTED_MODEL,
        SELECTED_CONFIGURATION,
        selected_features(training),
    )


def fit_lof(training: pd.DataFrame, neighbors: int = 35, contamination: float = 0.05):
    detector = sklearn_make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LocalOutlierFactor(
            n_neighbors=min(neighbors, max(len(training) - 1, 1)),
            contamination=contamination,
            novelty=True,
        ),
    )
    detector.fit(training[NUMERIC_FEATURES])
    return detector

