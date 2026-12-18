"""Create selected-model price-review and LOF profile flags."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.modeling.model_workflow import (
    DATA_PATH, NUMERIC_FEATURES, SELECTED_CONFIGURATION, SELECTED_MODEL, TARGET, add_make_model, fit_lof,
    split_dataset1, split_dataset2,
)


ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = ROOT / "outputs" / "results" / "anomaly_detection"
PREDICTIONS_PATH = ROOT / "outputs" / "results" / "model_evaluation" / "selected_model_evaluation_predictions.csv"
CANDIDATES_PATH = RESULT_DIR / "price_anomaly_candidates.csv"
THRESHOLDS_PATH = RESULT_DIR / "residual_thresholds.csv"
SUMMARY_PATH = RESULT_DIR / "anomaly_detection_summary.csv"
LOW_QUANTILE = 0.025
HIGH_QUANTILE = 0.975
LOF_NEIGHBORS = 35
LOF_CONTAMINATION = 0.05


def thresholds(values: pd.Series) -> tuple[float, float]:
    values = pd.to_numeric(values, errors="coerce").dropna()
    if values.empty:
        raise ValueError("No out-of-fold deviations are available for calibration.")
    return (
        float(values.quantile(LOW_QUANTILE)),
        float(values.quantile(HIGH_QUANTILE)),
    )


def main() -> None:
    data = add_make_model(pd.read_csv(DATA_PATH, parse_dates=["listing_date"]))
    data["listing_date"] = pd.to_datetime(data["listing_date"], utc=True)
    predictions = pd.read_csv(PREDICTIONS_PATH)
    predictions["listing_date"] = pd.to_datetime(predictions["listing_date"], utc=True)
    predictions["relative_deviation"] = (
        predictions["actual_lkr"] / predictions["predicted_lkr"].clip(lower=1) - 1
    )

    d1_train, d1_validation, d1_cutoff = split_dataset1(data)
    d2_early, d2_test, d2_cutoff = split_dataset2(data)
    development = pd.concat([data.loc[data["market_period"] == "earlier"], d2_early])
    cv_rows = predictions.loc[
        predictions["evaluation"].str.startswith("Combined forward-chaining CV fold")
    ].copy()
    d1_oof = cv_rows.loc[cv_rows["listing_date"] < pd.Timestamp(d1_cutoff, tz="UTC")]
    d2_oof = cv_rows
    demo_oof = predictions.loc[
        predictions["evaluation"].eq(
            "Full-history forward-chaining OOF (demo cutoff calibration)"
        )
    ].copy()

    evaluations = [
        (
            "Dataset 1 chronological validation",
            predictions.loc[predictions["evaluation"] == "Dataset 1 chronological validation"],
            d1_train,
            d1_oof,
            "Dataset 1 pre-validation out-of-fold deviations",
        ),
        (
            "Dataset 2 later-period test (latest 20% dates)",
            predictions.loc[predictions["evaluation"] == "Dataset 2 later-period test (latest 20% dates)"],
            pd.concat([data.loc[data["market_period"] == "earlier"], d2_early]),
            d2_oof,
            "All development-period out-of-fold deviations",
        ),
    ]
    candidate_frames = []
    threshold_rows = []
    summary_rows = []

    for evaluation, scored, training, calibration, calibration_name in evaluations:
        if scored.empty:
            raise ValueError(f"No selected-model predictions found for {evaluation}.")
        low, high = thresholds(calibration["relative_deviation"])
        subset = data.loc[scored["row_id"].astype(int)].copy()
        result = scored.copy()
        result["price_flag"] = np.select(
            [result["relative_deviation"] < low, result["relative_deviation"] > high],
            ["low", "high"], default="within_cutoffs",
        )
        result["evaluation"] = evaluation
        result["make"] = subset["make"].to_numpy()
        result["vehicle_model"] = subset["model"].to_numpy()
        result["year"] = (subset["listing_date"].dt.year - subset["vehicle_age_years"]).to_numpy()

        lof = fit_lof(training)
        result["unusual_vehicle_profile"] = lof.predict(subset[NUMERIC_FEATURES]) == -1
        result["lof_score"] = lof.decision_function(subset[NUMERIC_FEATURES])
        candidate_frames.append(result)
        threshold_rows.append({
            "evaluation": evaluation,
            "purpose": "evaluation",
            "model": SELECTED_MODEL,
            "configuration": SELECTED_CONFIGURATION,
            "low_relative_deviation": low,
            "high_relative_deviation": high,
            "calibration": calibration_name,
            "calibration_rows": len(calibration),
            "low_percentile": 100 * LOW_QUANTILE,
            "high_percentile": 100 * HIGH_QUANTILE,
        })
        summary_rows.append({
            "evaluation": evaluation,
            "prediction_model": SELECTED_MODEL,
            "configuration": SELECTED_CONFIGURATION,
            "listings": len(result),
            "low_price_flags": int(result["price_flag"].eq("low").sum()),
            "high_price_flags": int(result["price_flag"].eq("high").sum()),
            "within_cutoffs": int(result["price_flag"].eq("within_cutoffs").sum()),
            "unusual_vehicle_profiles": int(result["unusual_vehicle_profile"].sum()),
            "lof_neighbors": LOF_NEIGHBORS,
            "lof_contamination": LOF_CONTAMINATION,
        })

    if demo_oof.empty:
        raise ValueError(
            "Full-history OOF predictions are missing; refresh selected-model outputs first."
        )
    demo_low, demo_high = thresholds(demo_oof["relative_deviation"])
    threshold_rows.append({
        "evaluation": "Interactive demo (full-history forward-chaining OOF calibration)",
        "purpose": "demo",
        "model": SELECTED_MODEL,
        "configuration": SELECTED_CONFIGURATION,
        "low_relative_deviation": demo_low,
        "high_relative_deviation": demo_high,
        "calibration": "Full-history forward-chaining out-of-fold deviations",
        "calibration_rows": len(demo_oof),
        "low_percentile": 100 * LOW_QUANTILE,
        "high_percentile": 100 * HIGH_QUANTILE,
    })

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(candidate_frames, ignore_index=True).to_csv(CANDIDATES_PATH, index=False)
    pd.DataFrame(threshold_rows).to_csv(THRESHOLDS_PATH, index=False)
    pd.DataFrame(summary_rows).to_csv(SUMMARY_PATH, index=False)
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"Saved selected-model anomaly outputs under {RESULT_DIR.relative_to(ROOT)}")
    print("Flags are review candidates; no verified anomaly labels are available.")


if __name__ == "__main__":
    main()
