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
    if len(demo_thresholds) != 1:
        raise ValueError("Expected exactly one full-history demo cutoff row.")
    threshold = demo_thresholds.iloc[0]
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
        "lof": fit_lof(training),
        "explainer": explainer,
        "columns": columns,
        "preprocessing": preprocessing,
        "low_cutoff": float(threshold["low_relative_deviation"]),
        "high_cutoff": float(threshold["high_relative_deviation"]),
        "model_name": SELECTED_MODEL,
        "cutoff_calibration": threshold["calibration"],
        "cutoff_calibration_rows": int(threshold["calibration_rows"]),
    }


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
    expected = max(float(model.predict(vehicle[components["columns"]])[0]), 1.0)
    deviation = float(asking_price / expected - 1)
    if deviation < components["low_cutoff"]:
        price_flag = "low"
    elif deviation > components["high_cutoff"]:
        price_flag = "high"
    else:
        price_flag = "within cutoffs"
    unusual = bool(components["lof"].predict(vehicle[NUMERIC_FEATURES])[0] == -1)

    transformed = components["preprocessing"].transform(vehicle[components["columns"]])
    transformed = shap_matrix(transformed)
    explainer = components["explainer"]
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
    largest_features = [name.replace("_", " ").title() for name, _ in contributions[:3]]
    if len(largest_features) == 1:
        shap_summary = (
            "Relative to the SHAP reference prediction, the largest contribution to the "
            f"model's estimate came from {largest_features[0]}."
        )
    elif len(largest_features) == 2:
        shap_summary = (
            "Relative to the SHAP reference prediction, the largest contribution to the "
            f"model's estimate came from {largest_features[0]}, followed by {largest_features[1]}."
        )
    elif largest_features:
        shap_summary = (
            "Relative to the SHAP reference prediction, the largest contribution to the "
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
        "low_cutoff": components["low_cutoff"],
        "high_cutoff": components["high_cutoff"],
        "unusual_vehicle_profile": unusual,
        "reference_prediction_lkr": float(np.asarray(explainer.expected_value).reshape(-1)[0]),
        "shap_reference_description": (
            f"This is the model's average prediction for {BACKGROUND_SIZE} sampled training listings. "
            "SHAP uses it as a starting point; the contributions show how this vehicle's "
            "features shift the estimate."
        ),
        "shap_contributions": contributions,
        "shap_summary": shap_summary,
        "model_name": components["model_name"],
    }
