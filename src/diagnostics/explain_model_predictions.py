"""Explain selected-model Dataset 2 estimates with TreeSHAP."""

from pathlib import Path

import numpy as np
import pandas as pd
import shap

from src.modeling.model_workflow import (
    DATA_PATH, EVALUATION_MODEL_PATH, SELECTED_CONFIGURATION, SELECTED_MODEL,
    TARGET, add_make_model, model_approach, model_features, shap_matrix, split_dataset2,
)


ROOT = Path(__file__).resolve().parents[2]
ANOMALY_PATH = ROOT / "outputs" / "results" / "anomaly_detection" / "price_anomaly_candidates.csv"
OUTPUT_DIR = ROOT / "outputs" / "results" / "shap"
GLOBAL_PATH = OUTPUT_DIR / "shap_global_importance.csv"
LOCAL_PATH = OUTPUT_DIR / "shap_local_explanations.csv"
BACKGROUND_SIZE = 20
GLOBAL_SAMPLE_SIZE = 50
RANDOM_STATE = 42


def source_feature(encoded_name: str) -> str:
    name = encoded_name.split("__", 1)[-1]
    if name.startswith("make_model"):
        return "make_model"
    if name.startswith("make_"):
        return "make"
    if name.startswith("model_"):
        return "model"
    for category in ("transmission", "fuel_type", "condition"):
        if name == category or name.startswith(f"{category}_"):
            return category
    for numeric in ("vehicle_age_years", "engine_cc", "mileage_km", "usd_lkr_monthly_average"):
        if name == numeric:
            return numeric
    return name


def main() -> None:
    data = add_make_model(pd.read_csv(DATA_PATH, parse_dates=["listing_date"]))
    data["listing_date"] = pd.to_datetime(data["listing_date"], utc=True)
    d2_early, d2_test, _ = split_dataset2(data)
    development = pd.concat([data.loc[data["market_period"] == "earlier"], d2_early])
    model = __import__("joblib").load(EVALUATION_MODEL_PATH)
    anomalies = pd.read_csv(ANOMALY_PATH)
    cases = anomalies.loc[
        anomalies["evaluation"].eq("Dataset 2 later-period test (latest 20% dates)")
    ].copy()

    background_rows = development.sample(
        min(BACKGROUND_SIZE, len(development)), random_state=RANDOM_STATE
    )
    numeric, categories = model_features(
        SELECTED_CONFIGURATION, model_approach(SELECTED_MODEL)
    )
    columns = numeric + categories
    preprocessor = model.named_steps["preprocessing"]
    background = preprocessor.transform(background_rows[columns])
    explained_rows = d2_test.sample(
        min(GLOBAL_SAMPLE_SIZE, len(d2_test)), random_state=RANDOM_STATE
    )
    transformed = preprocessor.transform(explained_rows[columns])
    background = shap_matrix(background)
    transformed = shap_matrix(transformed)
    explainer = shap.TreeExplainer(
        model.named_steps["regression"], data=background,
        feature_perturbation="interventional",
    )
    shap_values = np.asarray(explainer.shap_values(transformed))
    names = [source_feature(name) for name in preprocessor.get_feature_names_out()]

    global_rows = []
    for feature in dict.fromkeys(names):
        selected = [index for index, name in enumerate(names) if name == feature]
        contributions = shap_values[:, selected].sum(axis=1)
        global_rows.append({
            "prediction_model": SELECTED_MODEL,
            "configuration": SELECTED_CONFIGURATION,
            "feature": feature,
            "mean_absolute_shap_lkr": float(np.abs(contributions).mean()),
            "explained_rows": len(explained_rows),
            "background_rows": len(background_rows),
        })

    # Select an in-range Toyota Aqua estimate and one low-price review case.
    candidate_cases = []
    aqua = cases.loc[
        cases["make"].astype(str).str.casefold().eq("toyota")
        & cases["vehicle_model"].astype(str).str.casefold().eq("aqua")
        & cases["price_flag"].eq("within_cutoffs")
    ]
    if not aqua.empty:
        candidate_cases.append(aqua.loc[aqua["relative_deviation"].abs().idxmin()])
    else:
        high = cases.loc[cases["price_flag"].eq("high")]
        if not high.empty:
            candidate_cases.append(high.loc[high["relative_deviation"].abs().idxmax()])

    for tail in ("high", "low"):
        flagged = cases.loc[cases["price_flag"].eq(tail)]
        if not flagged.empty:
            # Retain a low-price example alongside the representative listing.
            if tail == "low" or not candidate_cases:
                candidate_cases.append(flagged.loc[
                    flagged["relative_deviation"].abs().idxmax()
                ])
    local_rows = []
    expected_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    for case in candidate_cases:
        row_id = int(case["row_id"])
        row_position = int(np.flatnonzero(explained_rows.index.to_numpy() == row_id)[0]) if row_id in explained_rows.index else None
        if row_position is None:
            one = data.loc[[row_id], columns]
            transformed_one = preprocessor.transform(one)
            transformed_one = shap_matrix(transformed_one)
            values = np.asarray(explainer.shap_values(transformed_one))[0]
        else:
            values = shap_values[row_position]
        row = data.loc[row_id]
        contributions = {}
        for index, feature in enumerate(names):
            contributions[feature] = contributions.get(feature, 0.0) + float(values[index])
        for feature, contribution in contributions.items():
            local_rows.append({
                "prediction_model": SELECTED_MODEL,
                "configuration": SELECTED_CONFIGURATION,
                "price_flag": case["price_flag"],
                "listing_date": row["listing_date"].strftime("%Y-%m-%d"),
                "make": row["make"],
                "vehicle_model": row["model"],
                "year": row["year"],
                "actual_lkr": case["actual_lkr"],
                "predicted_lkr": case["predicted_lkr"],
                "relative_deviation": case["relative_deviation"],
                "reference_prediction_lkr": expected_value,
                "feature": feature,
                "shap_contribution_lkr": contribution,
            })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(global_rows).to_csv(GLOBAL_PATH, index=False)
    pd.DataFrame(local_rows).to_csv(LOCAL_PATH, index=False)
    print(f"Explained {len(explained_rows)} Dataset 2 listings with {len(background_rows)} development background rows.")
    print(f"Saved global SHAP summary: {GLOBAL_PATH.relative_to(ROOT)}")
    print(f"Saved local SHAP cases: {LOCAL_PATH.relative_to(ROOT)}")
    print("SHAP explains the estimated price; it does not explain or detect the price flag.")


if __name__ == "__main__":
    main()
