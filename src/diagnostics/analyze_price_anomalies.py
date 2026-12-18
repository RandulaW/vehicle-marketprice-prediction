"""Create selected-model price-review and vehicle-profile flags."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.diagnostics.peer_review import (
    GLOBAL_MAKE_MODEL,
    MIN_PRICE_OOF_ROWS,
    MIN_PROFILE_ROWS,
    make_threshold_rows,
    profile_detector_for_pair,
)
from src.modeling.model_workflow import (
    DATA_PATH,
    NUMERIC_FEATURES,
    SELECTED_CONFIGURATION,
    SELECTED_MODEL,
    add_make_model,
    split_dataset1,
    split_dataset2,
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


def attach_make_model(rows: pd.DataFrame, data: pd.DataFrame) -> pd.DataFrame:
    """Add pair labels to saved predictions using their original row IDs."""
    result = rows.copy()
    ids = result["row_id"].astype(int)
    result["make_model"] = data.loc[ids, "make_model"].to_numpy()
    return result


def apply_price_thresholds(
    scored: pd.DataFrame, threshold_rows: pd.DataFrame
) -> pd.DataFrame:
    result = scored.copy()
    global_row = threshold_rows.loc[
        threshold_rows["threshold_scope"].eq("global fallback")
    ].iloc[0]
    pair_rows = threshold_rows.loc[
        threshold_rows["threshold_scope"].eq("make-model")
    ].set_index("make_model")

    lows = []
    highs = []
    scopes = []
    calibration_counts = []
    for pair in result["make_model"].astype(str):
        selected = pair_rows.loc[pair] if pair in pair_rows.index else global_row
        lows.append(float(selected["low_relative_deviation"]))
        highs.append(float(selected["high_relative_deviation"]))
        scopes.append(str(selected["threshold_scope"]))
        calibration_counts.append(int(selected["calibration_rows"]))
    result["low_cutoff"] = lows
    result["high_cutoff"] = highs
    result["price_threshold_scope"] = scopes
    result["price_threshold_calibration_rows"] = calibration_counts
    result["price_flag"] = np.select(
        [result["relative_deviation"] < result["low_cutoff"],
         result["relative_deviation"] > result["high_cutoff"]],
        ["low", "high"],
        default="within_cutoffs",
    )
    return result


def apply_profile_flags(
    result: pd.DataFrame, training: pd.DataFrame
) -> pd.DataFrame:
    result = result.copy()
    result["unusual_vehicle_profile"] = False
    result["lof_score"] = np.nan
    result["profile_threshold_scope"] = "global fallback"
    result["profile_training_rows"] = 0
    detectors = {}

    for pair, indices in result.groupby("make_model", sort=False).groups.items():
        detector, scope, support = profile_detector_for_pair(
            training, str(pair), detectors, minimum_rows=MIN_PROFILE_ROWS
        )
        subset = result.loc[indices, NUMERIC_FEATURES]
        result.loc[indices, "unusual_vehicle_profile"] = (
            detector.predict(subset) == -1
        )
        result.loc[indices, "lof_score"] = detector.decision_function(subset)
        result.loc[indices, "profile_threshold_scope"] = scope
        result.loc[indices, "profile_training_rows"] = support
    return result


def make_summary(evaluation: str, result: pd.DataFrame) -> dict:
    return {
        "evaluation": evaluation,
        "prediction_model": SELECTED_MODEL,
        "configuration": SELECTED_CONFIGURATION,
        "listings": len(result),
        "low_price_flags": int(result["price_flag"].eq("low").sum()),
        "high_price_flags": int(result["price_flag"].eq("high").sum()),
        "within_cutoffs": int(result["price_flag"].eq("within_cutoffs").sum()),
        "make_model_price_flags": int(result["price_threshold_scope"].eq("make-model").sum()),
        "global_price_fallbacks": int(result["price_threshold_scope"].eq("global fallback").sum()),
        "unusual_vehicle_profiles": int(result["unusual_vehicle_profile"].sum()),
        "make_model_profile_checks": int(result["profile_threshold_scope"].eq("make-model").sum()),
        "global_profile_fallbacks": int(result["profile_threshold_scope"].eq("global fallback").sum()),
        "minimum_pair_oof_rows": MIN_PRICE_OOF_ROWS,
        "minimum_pair_profile_rows": MIN_PROFILE_ROWS,
        "lof_neighbors": LOF_NEIGHBORS,
        "lof_contamination": LOF_CONTAMINATION,
    }


def main() -> None:
    data = add_make_model(pd.read_csv(DATA_PATH, parse_dates=["listing_date"]))
    data["listing_date"] = pd.to_datetime(data["listing_date"], utc=True)
    predictions = pd.read_csv(PREDICTIONS_PATH)
    predictions["listing_date"] = pd.to_datetime(predictions["listing_date"], utc=True)
    predictions["relative_deviation"] = (
        predictions["actual_lkr"] / predictions["predicted_lkr"].clip(lower=1) - 1
    )
    predictions = attach_make_model(predictions, data)

    d1_train, _, d1_cutoff = split_dataset1(data)
    d2_early, _, _ = split_dataset2(data)
    development = pd.concat([data.loc[data["market_period"] == "earlier"], d2_early])
    cv_rows = predictions.loc[
        predictions["evaluation"].str.startswith("Combined forward-chaining CV fold")
    ].copy()
    d1_oof = cv_rows.loc[
        cv_rows["listing_date"] < pd.Timestamp(d1_cutoff, tz="UTC")
    ]
    demo_oof = predictions.loc[
        predictions["evaluation"].eq(
            "Full-history forward-chaining OOF (demo cutoff calibration)"
        )
    ].copy()

    evaluations = [
        (
            "Dataset 1 chronological validation",
            predictions.loc[predictions["evaluation"].eq(
                "Dataset 1 chronological validation"
            )],
            d1_train,
            d1_oof,
            "Dataset 1 pre-validation out-of-fold deviations",
        ),
        (
            "Dataset 2 later-period test (latest 20% dates)",
            predictions.loc[predictions["evaluation"].eq(
                "Dataset 2 later-period test (latest 20% dates)"
            )],
            development,
            cv_rows,
            "All development-period out-of-fold deviations",
        ),
    ]

    candidate_frames = []
    threshold_frames = []
    summary_rows = []
    for evaluation, scored, training, calibration, calibration_name in evaluations:
        if scored.empty:
            raise ValueError(f"No selected-model predictions found for {evaluation}.")
        if calibration.empty:
            raise ValueError(f"No OOF rows available to calibrate {evaluation}.")

        limits = make_threshold_rows(
            calibration,
            evaluation=evaluation,
            purpose="evaluation",
            model=SELECTED_MODEL,
            configuration=SELECTED_CONFIGURATION,
            calibration_name=calibration_name,
            low_quantile=LOW_QUANTILE,
            high_quantile=HIGH_QUANTILE,
        )
        result = apply_price_thresholds(scored, limits)
        subset = data.loc[result["row_id"].astype(int)]
        result["make"] = subset["make"].to_numpy()
        result["vehicle_model"] = subset["model"].to_numpy()
        for feature in NUMERIC_FEATURES:
            result[feature] = subset[feature].to_numpy()
        result["year"] = (
            subset["listing_date"].dt.year - subset["vehicle_age_years"]
        ).to_numpy()
        result = apply_profile_flags(result, training)
        candidate_frames.append(result)
        threshold_frames.append(limits)
        summary_rows.append(make_summary(evaluation, result))

    if demo_oof.empty:
        raise ValueError(
            "Full-history OOF predictions are missing; refresh selected-model outputs first."
        )
    demo_limits = make_threshold_rows(
        demo_oof,
        evaluation="Interactive demo (full-history forward-chaining OOF calibration)",
        purpose="demo",
        model=SELECTED_MODEL,
        configuration=SELECTED_CONFIGURATION,
        calibration_name="Full-history forward-chaining out-of-fold deviations",
        low_quantile=LOW_QUANTILE,
        high_quantile=HIGH_QUANTILE,
    )
    threshold_frames.append(demo_limits)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    candidates = pd.concat(candidate_frames, ignore_index=True)
    thresholds = pd.concat(threshold_frames, ignore_index=True)
    summary = pd.DataFrame(summary_rows)
    candidates.to_csv(CANDIDATES_PATH, index=False)
    thresholds.to_csv(THRESHOLDS_PATH, index=False)
    summary.to_csv(SUMMARY_PATH, index=False)
    print(summary.to_string(index=False))
    aqua = demo_limits.loc[
        demo_limits["make_model"].eq("toyota | aqua")
    ]
    if not aqua.empty:
        row = aqua.iloc[0]
        print(
            "Toyota Aqua demo cutoffs: "
            f"{row['low_relative_deviation']:+.1%} / "
            f"{row['high_relative_deviation']:+.1%} "
            f"({int(row['calibration_rows']):,} OOF rows)"
        )
    print(f"Saved selected-model review outputs under {RESULT_DIR.relative_to(ROOT)}")
    print("Flags are review candidates; no verified anomaly labels are available.")


if __name__ == "__main__":
    main()
