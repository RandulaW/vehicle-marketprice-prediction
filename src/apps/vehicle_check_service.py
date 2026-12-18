"""Shared vehicle price check used by the CLI and Streamlit demonstration."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from src.modeling.model_workflow import (
    DATA_PATH, FINAL_MODEL_PATH, MARKET_DATA_PATH, NUMERIC_FEATURES,
    SELECTED_CONFIGURATION, SELECTED_MODEL, add_make_model, fit_lof,
    model_approach, model_features, shap_matrix,
)
from src.diagnostics.peer_review import (
    GLOBAL_MAKE_MODEL,
    MIN_SHAP_BACKGROUND_ROWS,
    MIN_PROFILE_ROWS,
    profile_detector_for_pair,
    select_background_rows,
    threshold_for_pair,
)


ROOT = Path(__file__).resolve().parents[2]
THRESHOLD_PATH = ROOT / "outputs" / "results" / "anomaly_detection" / "residual_thresholds.csv"
BACKGROUND_SIZE = 20


def load_components() -> dict:
    """Load the final fitted model and prepare reusable review components."""
    data = add_make_model(pd.read_csv(DATA_PATH, parse_dates=["listing_date"]))
    model = joblib.load(FINAL_MODEL_PATH)
    market = pd.read_csv(MARKET_DATA_PATH)
    thresholds = pd.read_csv(THRESHOLD_PATH)
    if "purpose" not in thresholds:
        raise ValueError(
            "Demo cutoff calibration is missing. Run the selected-model refresh and anomaly analysis."
        )
    demo_thresholds = thresholds.loc[thresholds["purpose"].eq("demo")]
    if demo_thresholds.empty or "threshold_scope" not in demo_thresholds:
        raise ValueError(
            "Make-model demo cutoffs are missing. Run the selected-model anomaly analysis."
        )
    global_threshold = demo_thresholds.loc[
        demo_thresholds["threshold_scope"].eq("global fallback")
    ]
    if len(global_threshold) != 1:
        raise ValueError("Expected one global fallback demo cutoff row.")
    global_threshold = global_threshold.iloc[0]
    training = data
    observed_vehicle_months = set(
        pd.to_datetime(data["listing_date"], utc=True, errors="coerce")
        .dt.strftime("%Y-%m")
        .dropna()
        .astype(str)
    )
    numeric, categories = model_features(SELECTED_CONFIGURATION, model_approach(SELECTED_MODEL))
    columns = numeric + categories
    background_rows = training.sample(min(BACKGROUND_SIZE, len(training)), random_state=42)
    preprocessing = model.named_steps["preprocessing"]
    background = preprocessing.transform(background_rows[columns])
    background = shap_matrix(background)
    explainer = shap.TreeExplainer(
        model.named_steps["regression"], data=background,
        feature_perturbation="interventional",
    )
    return {
        "data": data,
        "observed_vehicle_months": observed_vehicle_months,
        "earliest_vehicle_month": min(observed_vehicle_months),
        "latest_vehicle_month": max(observed_vehicle_months),
        "model": model,
        "market": market,
        "lof_models": {GLOBAL_MAKE_MODEL: fit_lof(training)},
        "explainer_models": {
            GLOBAL_MAKE_MODEL: {
                "explainer": explainer,
                "scope": "global fallback",
                "rows": len(background_rows),
            }
        },
        "global_background_rows": background_rows,
        "demo_thresholds": demo_thresholds,
        "columns": columns,
        "preprocessing": preprocessing,
        "low_cutoff": float(global_threshold["low_relative_deviation"]),
        "high_cutoff": float(global_threshold["high_relative_deviation"]),
        "model_name": SELECTED_MODEL,
        "cutoff_calibration": global_threshold["calibration"],
        "cutoff_calibration_rows": int(global_threshold["calibration_rows"]),
    }


def get_pair_explainer(components: dict, make_model: str) -> dict:
    """Get a cached pair-based TreeSHAP explainer or the global fallback."""
    key = str(make_model)
    cached = components["explainer_models"].get(key)
    if cached is not None:
        return cached
    training = components["data"]
    background_rows, scope = select_background_rows(
        training,
        key,
        size=BACKGROUND_SIZE,
        random_state=42,
        minimum_rows=MIN_SHAP_BACKGROUND_ROWS,
    )
    if scope != "make-model":
        return components["explainer_models"][GLOBAL_MAKE_MODEL]
    transformed = components["preprocessing"].transform(
        background_rows[components["columns"]]
    )
    transformed = shap_matrix(transformed)
    explainer = shap.TreeExplainer(
        components["model"].named_steps["regression"],
        data=transformed,
        feature_perturbation="interventional",
    )
    cached = {"explainer": explainer, "scope": scope, "rows": len(background_rows)}
    components["explainer_models"][key] = cached
    return cached


def listing_month_coverage_note(components: dict, listing_month: str) -> str | None:
    """Return a neutral note when a month has no vehicle-training listings."""
    if listing_month in components["observed_vehicle_months"]:
        return None
    if listing_month < components["earliest_vehicle_month"]:
        return (
            "Outside observed vehicle-data period: training listings begin in "
            f"{components['earliest_vehicle_month']}."
        )
    if listing_month > components["latest_vehicle_month"]:
        return (
            "Outside observed vehicle-data period: the latest training listings "
            f"are from {components['latest_vehicle_month']}."
        )
    return (
        "No vehicle listings from this month were available in training; "
        "the project data cover separate periods."
    )


def build_vehicle(components: dict, listing_month: str, year: int, engine_cc: float,
                  mileage_km: float, make: str, model: str, transmission: str,
                  fuel_type: str, condition: str) -> pd.DataFrame:
    market_row = components["market"].loc[
        components["market"]["listing_month"].eq(listing_month)
    ]
    if market_row.empty:
        raise ValueError("No saved monthly exchange-rate context is available for that month.")
    context = market_row.iloc[0]
    row = pd.DataFrame([{
        "vehicle_age_years": int(listing_month[:4]) - int(year),
        "engine_cc": float(engine_cc),
        "mileage_km": float(mileage_km),
        "make": str(make).strip().casefold(),
        "model": str(model).strip().casefold(),
        "make_model": f"{str(make).strip().casefold()} | {str(model).strip().casefold()}",
        "transmission": str(transmission).strip().casefold(),
        "fuel_type": str(fuel_type).strip().casefold(),
        "condition": str(condition).strip().casefold(),
        "usd_lkr_monthly_average": float(context["usd_lkr_monthly_average"]),
    }])
    if row.loc[0, "vehicle_age_years"] < 0:
        raise ValueError("Manufacturing year cannot be later than listing year.")
    return row


def evaluate_vehicle(components: dict, vehicle: pd.DataFrame, asking_price: float) -> dict:
    model = components["model"]
    make_model = str(vehicle.iloc[0]["make_model"])
    expected = max(float(model.predict(vehicle[components["columns"]])[0]), 1.0)
    deviation = float(asking_price / expected - 1)
    selected_threshold = threshold_for_pair(components["demo_thresholds"], make_model)
    low_cutoff = float(selected_threshold["low_relative_deviation"])
    high_cutoff = float(selected_threshold["high_relative_deviation"])
    if deviation < low_cutoff:
        price_flag = "low"
    elif deviation > high_cutoff:
        price_flag = "high"
    else:
        price_flag = "within cutoffs"
    profile_detector, profile_scope, profile_rows = profile_detector_for_pair(
        components["data"], make_model, components["lof_models"],
        minimum_rows=MIN_PROFILE_ROWS,
    )
    unusual = bool(profile_detector.predict(vehicle[NUMERIC_FEATURES])[0] == -1)

    transformed = components["preprocessing"].transform(vehicle[components["columns"]])
    transformed = shap_matrix(transformed)
    selected_explainer = get_pair_explainer(components, make_model)
    explainer = selected_explainer["explainer"]
    contributions = np.asarray(explainer.shap_values(transformed))[0]
    feature_names = components["preprocessing"].get_feature_names_out()
    grouped = {}
    for name, value in zip(feature_names, contributions):
        short = name.split("__", 1)[-1]
        if short.startswith("make_model"):
            source = "make_model"
        else:
            if short.startswith("make_"):
                short = "make"
            elif short.startswith("model_"):
                short = "model"
            source = next((field for field in (
                "vehicle_age_years", "engine_cc", "mileage_km", "usd_lkr_monthly_average",
                "transmission", "fuel_type", "condition",
            ) if short == field or short.startswith(field + "_")), short)
        grouped[source] = grouped.get(source, 0.0) + float(value)
    contributions = sorted(
        grouped.items(), key=lambda item: (-abs(item[1]), item[0])
    )
    # The UI and CLI display whole LKR; omit values that would appear as zero.
    contributions = [
        (name, value) for name, value in contributions if round(value) != 0
    ]
    largest_features = [name.replace("_", " ").title() for name, _ in contributions[:3]]
    if len(largest_features) == 1:
        shap_summary = (
            "Compared with the starting estimate, the largest influence on the "
            f"model's estimate came from {largest_features[0]}."
        )
    elif len(largest_features) == 2:
        shap_summary = (
            "Compared with the starting estimate, the largest influence on the "
            f"model's estimate came from {largest_features[0]}, followed by {largest_features[1]}."
        )
    elif largest_features:
        shap_summary = (
            "Compared with the starting estimate, the largest influence on the "
            f"model's estimate came from {largest_features[0]}, followed by "
            f"{largest_features[1]} and {largest_features[2]}."
        )
    else:
        shap_summary = "No feature contributions were available for this estimate."
    return {
        "estimate_lkr": expected,
        "asking_price_lkr": float(asking_price),
        "relative_deviation": deviation,
        "price_flag": price_flag,
        "low_cutoff": low_cutoff,
        "high_cutoff": high_cutoff,
        "price_threshold_scope": str(selected_threshold["threshold_scope"]),
        "price_threshold_calibration_rows": int(selected_threshold["calibration_rows"]),
        "unusual_vehicle_profile": unusual,
        "profile_scope": profile_scope,
        "profile_training_rows": int(profile_rows),
        "reference_prediction_lkr": float(np.asarray(explainer.expected_value).reshape(-1)[0]),
        "shap_reference_description": (
            f"This starting reference price comes from past {vehicle.iloc[0]['make'].title()} "
            f"{vehicle.iloc[0]['model'].title()} listings. The details below show how this "
            "vehicle shifts it to the estimated price."
            if selected_explainer["scope"] == "make-model"
            else "This starting reference price comes from past vehicle listings overall "
            "because there are too few matching listings. The details below show how this "
            "vehicle shifts it to the estimated price."
        ),
        "shap_background_scope": selected_explainer["scope"],
        "shap_background_rows": int(selected_explainer["rows"]),
        "shap_contributions": contributions,
        "shap_summary": shap_summary,
        "model_name": components["model_name"],
    }
