"""Explain selected-model Dataset 2 estimates with TreeSHAP."""

from pathlib import Path

import numpy as np
import pandas as pd
import shap
import joblib

from src.diagnostics.peer_review import (
    MIN_SHAP_BACKGROUND_ROWS,
    select_background_rows,
)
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
    model = joblib.load(EVALUATION_MODEL_PATH)
    anomalies = pd.read_csv(ANOMALY_PATH)
    cases = anomalies.loc[
        anomalies["evaluation"].eq("Dataset 2 later-period test (latest 20% dates)")
    ].copy()

    numeric, categories = model_features(
        SELECTED_CONFIGURATION, model_approach(SELECTED_MODEL)
    )
    columns = numeric + categories
    preprocessor = model.named_steps["preprocessing"]
    names = [source_feature(name) for name in preprocessor.get_feature_names_out()]

    explained_rows = d2_test.sample(
        min(GLOBAL_SAMPLE_SIZE, len(d2_test)), random_state=RANDOM_STATE
    )
    explainers = {}

    def get_explainer(make_model: str):
        if make_model not in explainers:
            background_rows, scope = select_background_rows(
                development,
                make_model,
                size=BACKGROUND_SIZE,
                random_state=RANDOM_STATE,
            )
            background = preprocessor.transform(background_rows[columns])
            background = shap_matrix(background)
            explainers[make_model] = {
                "explainer": shap.TreeExplainer(
                    model.named_steps["regression"],
                    data=background,
                    feature_perturbation="interventional",
                ),
                "scope": scope,
                "rows": len(background_rows),
            }
        return explainers[make_model]

    values_by_row = {}
    for make_model, group in explained_rows.groupby("make_model", sort=False):
        selected = get_explainer(str(make_model))
        transformed = preprocessor.transform(group[columns])
        transformed = shap_matrix(transformed)
        values = np.asarray(selected["explainer"].shap_values(transformed))
        for row_id, values_for_row in zip(group.index, values):
            values_by_row[int(row_id)] = values_for_row

    global_rows = []
    for feature in dict.fromkeys(names):
        selected = [index for index, name in enumerate(names) if name == feature]
        contributions = np.asarray([
            values_by_row[int(row_id)][selected].sum()
            for row_id in explained_rows.index
        ])
        global_rows.append({
            "prediction_model": SELECTED_MODEL,
            "configuration": SELECTED_CONFIGURATION,
            "feature": feature,
            "mean_absolute_shap_lkr": float(np.abs(contributions).mean()),
            "explained_rows": len(explained_rows),
            "background_rows": BACKGROUND_SIZE,
            "background_selection": (
                "make-model-specific when at least "
                f"{MIN_SHAP_BACKGROUND_ROWS} development listings are available; global otherwise"
            ),
        })

    # Select a Toyota Aqua example plus the strongest high- and low-price cases.
    candidate_cases = []
    aqua = cases.loc[
        cases["make"].astype(str).str.casefold().eq("toyota")
        & cases["vehicle_model"].astype(str).str.casefold().eq("aqua")
    ]
    if not aqua.empty:
        in_range = aqua.loc[aqua["price_flag"].eq("within_cutoffs")]
        pool = in_range if not in_range.empty else aqua
        candidate_cases.append(pool.loc[pool["relative_deviation"].abs().idxmin()])

    for tail in ("high", "low"):
        flagged = cases.loc[cases["price_flag"].eq(tail)]
        if not flagged.empty:
            case = flagged.loc[flagged["relative_deviation"].abs().idxmax()]
            if all(int(existing["row_id"]) != int(case["row_id"]) for existing in candidate_cases):
                candidate_cases.append(case)
    local_rows = []
    for case in candidate_cases:
        row_id = int(case["row_id"])
        row = data.loc[row_id]
        pair_explainer = get_explainer(str(row["make_model"]))
        if row_id in values_by_row:
            values = values_by_row[row_id]
        else:
            one = preprocessor.transform(data.loc[[row_id], columns])
            one = shap_matrix(one)
            values = np.asarray(pair_explainer["explainer"].shap_values(one))[0]
        expected_value = float(
            np.asarray(pair_explainer["explainer"].expected_value).reshape(-1)[0]
        )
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
                "shap_background_scope": pair_explainer["scope"],
                "shap_background_rows": pair_explainer["rows"],
                "feature": feature,
                "shap_contribution_lkr": contribution,
            })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(global_rows).to_csv(GLOBAL_PATH, index=False)
    pd.DataFrame(local_rows).to_csv(LOCAL_PATH, index=False)
    print(
        f"Explained {len(explained_rows)} Dataset 2 listings with make-model SHAP "
        "backgrounds where supported and global fallback otherwise."
    )
    print(f"Saved global SHAP summary: {GLOBAL_PATH.relative_to(ROOT)}")
    print(f"Saved local SHAP cases: {LOCAL_PATH.relative_to(ROOT)}")
    print("SHAP explains the estimated price; it does not explain or detect the price flag.")


if __name__ == "__main__":
    main()
