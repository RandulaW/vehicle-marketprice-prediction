"""Evaluate all project model candidates on shared chronological splits."""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import sys
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.modeling.model_workflow import (
    DATA_PATH,
    EVALUATION_MODEL_PATH,
    FEATURE_CONFIGURATIONS,
    FINAL_MODEL_PATH,
    MODEL_DIR,
    SELECTED_CONFIGURATION,
    SELECTED_MODEL,
    TARGET,
    add_make_model,
    estimators,
    fit_model,
    predict_model,
    split_dataset1,
    split_dataset2,
    split_development_folds,
)

ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = ROOT / "outputs" / "results" / "model_evaluation"
RESULTS_PATH = RESULT_DIR / "model_evaluation_results.csv"
PREDICTIONS_PATH = RESULT_DIR / "selected_model_evaluation_predictions.csv"
ALL_MODEL_PREDICTIONS_PATH = RESULT_DIR / "dataset2_latest20_all_model_predictions.csv"
MAKE_MODEL_COVERAGE_PATH = RESULT_DIR / "make_model_split_coverage.csv"
MEDIAN_CONFIGURATION = "Feature-free median"
TEST_EVALUATION = "Dataset 2 later-period test (latest 20% dates)"
FULL_D2_EVALUATION = "Dataset 1 training; full Dataset 2 test"


def score(actual, predicted):
    return {
        "mae_lkr": mean_absolute_error(actual, predicted),
        "rmse_lkr": np.sqrt(mean_squared_error(actual, predicted)),
        "r2": r2_score(actual, predicted),
    }


def record_score(rows, configuration, model, evaluation, fold, training, scored, prediction):
    rows.append({
        "configuration": configuration,
        "model": model,
        "evaluation": evaluation,
        "fold": fold if fold is not None else "",
        "training_rows": len(training),
        "evaluation_rows": len(scored),
        "evaluation_start": scored["listing_date"].min().date(),
        "evaluation_end": scored["listing_date"].max().date(),
        **score(scored[TARGET], prediction),
    })


def make_model_coverage_row(evaluation, fold, training, scored, strategy="Standard evaluation"):
    """Summarize whether evaluation listings use make-model pairs seen in training."""
    training_pair_counts = training["make_model"].value_counts()
    training_pairs = set(training_pair_counts.index)
    evaluation_seen = scored["make_model"].isin(training_pairs)
    seen_pairs = set(scored.loc[evaluation_seen, "make_model"])
    return {
        "evaluation": evaluation,
        "fold": fold if fold is not None else "",
        "training_strategy": strategy,
        "training_rows": len(training),
        "evaluation_rows": len(scored),
        "training_distinct_make_model_pairs": training["make_model"].nunique(),
        "training_pairs_with_30plus_rows": int((training_pair_counts >= 30).sum()),
        "evaluation_distinct_make_model_pairs": scored["make_model"].nunique(),
        "evaluation_pairs_seen_in_training": len(seen_pairs),
        "evaluation_pairs_unseen_in_training": (
            scored["make_model"].nunique() - len(seen_pairs)
        ),
        "evaluation_rows_with_pair_seen_in_training": int(evaluation_seen.sum()),
        "evaluation_rows_with_pair_unseen_in_training": int((~evaluation_seen).sum()),
        "evaluation_rows_seen_pair_pct": 100 * evaluation_seen.mean(),
    }


def make_model_coverage_summary(data, d1_train, d1_validation,
                                d2_test, development):
    """Create pair-coverage summaries for the project's temporal evaluations."""
    rows = [
        make_model_coverage_row(
            "Dataset 1 chronological validation", None, d1_train, d1_validation,
        ),
        make_model_coverage_row(
            FULL_D2_EVALUATION, None,
            data.loc[data["market_period"].eq("earlier")],
            data.loc[data["market_period"].eq("later")],
        ),
        make_model_coverage_row(TEST_EVALUATION, None, development, d2_test),
    ]
    for fold, training, scored in split_development_folds(development):
        rows.append(make_model_coverage_row(
            "Combined forward-chaining CV", fold, training, scored,
        ))

    dataset1 = data.loc[data["market_period"].eq("earlier")].copy()
    strategy_training = [
        ("Dataset 1 only; all pairs", dataset1, False),
        ("Dataset 1 + early Dataset 2; all pairs", development, False),
        ("Dataset 1 only; at least 30 training rows per pair", dataset1, True),
        ("Dataset 1 + early Dataset 2; at least 30 training rows per pair", development, True),
    ]
    for strategy, source, filter_rare in strategy_training:
        training = source
        if filter_rare:
            counts = source["make_model"].value_counts()
            training = source.loc[source["make_model"].isin(counts[counts >= 30].index)]
        rows.append(make_model_coverage_row(
            TEST_EVALUATION, None, training, d2_test, strategy,
        ))
    return pd.DataFrame(rows)


def median_score(rows, evaluation, training, scored, fold=None):
    baseline = DummyRegressor(strategy="median")
    baseline.fit(np.zeros((len(training), 1)), training[TARGET])
    predicted = baseline.predict(np.zeros((len(scored), 1)))
    record_score(
        rows, MEDIAN_CONFIGURATION, "Median baseline", evaluation, fold,
        training, scored, predicted,
    )


def evaluate_full_dataset2_comparison(data, candidate_names):
    """Evaluate Dataset 1-trained candidates against every Dataset 2 listing."""
    training = data.loc[data["market_period"] == "earlier"].copy()
    scored = data.loc[data["market_period"] == "later"].copy()
    rows = []
    median_score(rows, FULL_D2_EVALUATION, training, scored)
    for configuration in FEATURE_CONFIGURATIONS:
        for model_name in candidate_names:
            print(
                f"Fit {configuration} / {model_name}: {FULL_D2_EVALUATION}",
                flush=True,
            )
            fitted = fit_model(model_name, configuration, training)
            prediction = predict_model(model_name, configuration, fitted, scored)
            record_score(
                rows, configuration, model_name, FULL_D2_EVALUATION,
                None, training, scored, prediction,
            )
    return pd.DataFrame(rows)


def evaluate(rows, selected_predictions, model_name, configuration,
             evaluation, fold, training, scored, all_model_predictions=None):
    fitted = fit_model(model_name, configuration, training)
    predicted = predict_model(model_name, configuration, fitted, scored)
    record_score(
        rows, configuration, model_name, evaluation, fold,
        training, scored, predicted,
    )
    if model_name == SELECTED_MODEL and configuration == SELECTED_CONFIGURATION:
        selected_predictions.append(pd.DataFrame({
            "model": model_name,
            "configuration": configuration,
            "evaluation": evaluation,
            "fold": fold,
            "row_id": scored.index.to_numpy(),
            "listing_date": scored["listing_date"].dt.strftime("%Y-%m-%d").to_numpy(),
            "dataset": scored["dataset"].to_numpy(),
            "actual_lkr": scored[TARGET].to_numpy(),
            "predicted_lkr": predicted,
        }))
    if (
        all_model_predictions is not None
        and evaluation == TEST_EVALUATION
        and configuration == SELECTED_CONFIGURATION
    ):
        all_model_predictions.append(pd.DataFrame({
            "model": model_name,
            "configuration": configuration,
            "evaluation": evaluation,
            "row_id": scored.index.to_numpy(),
            "listing_date": scored["listing_date"].dt.strftime("%Y-%m-%d").to_numpy(),
            "dataset": scored["dataset"].to_numpy(),
            "actual_lkr": scored[TARGET].to_numpy(),
            "predicted_lkr": predicted,
        }))
    return fitted


def evaluate_make_model_strategies(
    data, d2_early, d2_test, d1_cutoff, d2_cutoff, candidates=None,
):
    """Compare training support rules on all listings in the latest Dataset 2 test split."""
    d1 = data.loc[data["market_period"] == "earlier"].copy()
    development = pd.concat([d1, d2_early]).sort_values("listing_date")
    if candidates is None:
        candidates = [
            ("Random Forest", "A: vehicle-only"),
            ("Random Forest", "B: vehicle + USD/LKR"),
            ("Random Forest (make-model target encoding)", "A: vehicle-only"),
            ("Random Forest (make-model target encoding)", "B: vehicle + USD/LKR"),
            ("XGBoost depth 8 (make-model target encoding)", "A: vehicle-only"),
            ("XGBoost depth 8 (make-model target encoding)", "B: vehicle + USD/LKR"),
            ("CatBoost make-model", "A: vehicle-only"),
            ("CatBoost make-model", "B: vehicle + USD/LKR"),
        ]
    full_evaluation = "Dataset 2 later-period test (latest 20% dates)"
    strategies = [
        ("Dataset 1 only; all pairs", d1, False,
         full_evaluation),
        ("Dataset 1 + early Dataset 2; all pairs", development, False,
         full_evaluation),
        ("Dataset 1 only; at least 30 training rows per pair", d1, True,
         full_evaluation),
        ("Dataset 1 + early Dataset 2; at least 30 training rows per pair", development, True,
         full_evaluation),
    ]
    rows = []
    for strategy_name, source_training, apply_support_rule, evaluation in strategies:
        training = source_training.copy()
        if apply_support_rule:
            counts = training["make_model"].value_counts()
            training = training.loc[
                training["make_model"].isin(counts.loc[counts >= 30].index)
            ].copy()
        for model_name, configuration in candidates:
            print(f"Fit strategy: {strategy_name} / {model_name} / {configuration}", flush=True)
            model = fit_model(model_name, configuration, training)
            predicted = predict_model(model_name, configuration, model, d2_test)
            rows.append({
                "configuration": configuration,
                "model": model_name,
                "evaluation": evaluation,
                "fold": "",
                "training_rows": len(training),
                "evaluation_rows": len(d2_test),
                "evaluation_start": d2_test["listing_date"].min().date(),
                "evaluation_end": d2_test["listing_date"].max().date(),
                **score(d2_test[TARGET], predicted),
                "selected_for_demo": False,
                "dataset1_validation_cutoff": str(pd.Timestamp(d1_cutoff).date()),
                "dataset2_test_cutoff": str(pd.Timestamp(d2_cutoff).date()),
                "training_strategy": strategy_name,
            })
    print(f"All training strategies evaluated on all {len(d2_test):,} latest-period Dataset 2 test listings.")
    return pd.DataFrame(rows)


def add_cv_means(results):
    cv = results.loc[results["evaluation"].str.startswith(
        "Combined forward-chaining CV fold"
    )]
    means = cv.groupby(["configuration", "model"], as_index=False).agg(
        training_rows=("training_rows", "mean"),
        evaluation_rows=("evaluation_rows", "sum"),
        evaluation_start=("evaluation_start", "min"),
        evaluation_end=("evaluation_end", "max"),
        mae_lkr=("mae_lkr", "mean"),
        rmse_lkr=("rmse_lkr", "mean"),
        r2=("r2", "mean"),
    )
    means["evaluation"] = "Combined forward-chaining CV mean (5 folds)"
    means["fold"] = "mean"
    return pd.concat([results, means[results.columns]], ignore_index=True)


def main():
    data = pd.read_csv(DATA_PATH, parse_dates=["listing_date"])
    data["listing_date"] = pd.to_datetime(data["listing_date"], utc=True)
    data = add_make_model(data)
    d1_train, d1_validation, d1_cutoff = split_dataset1(data)
    d2_early, d2_test, d2_cutoff = split_dataset2(data)
    development = pd.concat([
        data.loc[data["market_period"] == "earlier"],
        d2_early,
    ]).sort_values("listing_date")
    print(
        f"Dataset 1 validation starts {pd.Timestamp(d1_cutoff).date()}; "
        f"Dataset 2 test starts {pd.Timestamp(d2_cutoff).date()}."
    )
    print(
        f"Development training pool: {len(development):,}; "
        f"Dataset 2 test listings: {len(d2_test):,}."
    )

    rows = []
    selected_predictions = []
    all_model_predictions = []
    candidate_names = [model[0] for model in estimators()]
    median_score(rows, "Dataset 1 chronological validation", d1_train, d1_validation)
    median_score(rows, TEST_EVALUATION, development, d2_test)

    for configuration in FEATURE_CONFIGURATIONS:
        for model_name in candidate_names:
            print(f"Fit {configuration} / {model_name}: Dataset 1 validation", flush=True)
            evaluate(
                rows, selected_predictions, model_name, configuration,
                "Dataset 1 chronological validation", None, d1_train, d1_validation,
            )

    for fold, training, scored in split_development_folds(development):
        evaluation = f"Combined forward-chaining CV fold {fold}"
        median_score(rows, evaluation, training, scored, fold)
        for configuration in FEATURE_CONFIGURATIONS:
            for model_name in candidate_names:
                print(f"Fit {configuration} / {model_name}: {evaluation}", flush=True)
                evaluate(
                    rows, selected_predictions, model_name, configuration,
                    evaluation, fold, training, scored,
                )

    cv_scores = pd.DataFrame(rows)
    cv_scores = cv_scores.loc[
        cv_scores["evaluation"].str.startswith("Combined forward-chaining CV fold")
        & cv_scores["model"].ne("Median baseline")
    ]
    winner = cv_scores.groupby(["configuration", "model"])["mae_lkr"].mean().idxmin()
    print(
        f"Configured demo model: {SELECTED_MODEL} / {SELECTED_CONFIGURATION}. "
        f"Lowest forward-CV MAE candidate: {winner[1]} / {winner[0]}; "
        "final selection also considers later-period evaluation results."
    )

    selected_test_model = None
    for configuration in FEATURE_CONFIGURATIONS:
        for model_name in candidate_names:
            print(f"Fit {configuration} / {model_name}: {TEST_EVALUATION}", flush=True)
            fitted = evaluate(
                rows, selected_predictions, model_name, configuration,
                TEST_EVALUATION, None, development, d2_test,
                all_model_predictions=all_model_predictions,
            )
            if model_name == SELECTED_MODEL and configuration == SELECTED_CONFIGURATION:
                selected_test_model = fitted
    if selected_test_model is None:
        raise RuntimeError("The selected model was not fitted on the Dataset 2 test split.")

    # Calibrate the interactive demo on full-history OOF predictions. Each
    # listing is scored by an expanding-window model that excludes that listing.
    for fold, training, scored in split_development_folds(data):
        print(f"Fit selected model: full-history demo OOF fold {fold}", flush=True)
        fitted = fit_model(SELECTED_MODEL, SELECTED_CONFIGURATION, training)
        prediction = predict_model(SELECTED_MODEL, SELECTED_CONFIGURATION, fitted, scored)
        selected_predictions.append(pd.DataFrame({
            "model": SELECTED_MODEL,
            "configuration": SELECTED_CONFIGURATION,
            "evaluation": "Full-history forward-chaining OOF (demo cutoff calibration)",
            "fold": fold,
            "row_id": scored.index.to_numpy(),
            "listing_date": scored["listing_date"].dt.strftime("%Y-%m-%d").to_numpy(),
            "dataset": scored["dataset"].to_numpy(),
            "actual_lkr": scored[TARGET].to_numpy(),
            "predicted_lkr": prediction,
        }))

    rows.extend(evaluate_full_dataset2_comparison(data, candidate_names).to_dict("records"))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_test_model, EVALUATION_MODEL_PATH)
    final_model = fit_model(SELECTED_MODEL, SELECTED_CONFIGURATION, data)
    joblib.dump(final_model, FINAL_MODEL_PATH)

    strategy_results = evaluate_make_model_strategies(
        data, d2_early, d2_test, d1_cutoff, d2_cutoff,
    )
    coverage = make_model_coverage_summary(
        data, d1_train, d1_validation, d2_test, development,
    )
    results = add_cv_means(pd.DataFrame(rows))
    results["training_strategy"] = "Standard model evaluation"
    results["selected_for_demo"] = (
        results["model"].eq(SELECTED_MODEL)
        & results["configuration"].eq(SELECTED_CONFIGURATION)
    )
    results["dataset1_validation_cutoff"] = str(pd.Timestamp(d1_cutoff).date())
    results["dataset2_test_cutoff"] = str(pd.Timestamp(d2_cutoff).date())
    results = results[[
        "configuration", "model", "training_strategy", "evaluation", "fold", "training_rows",
        "evaluation_rows", "evaluation_start", "evaluation_end",
        "mae_lkr", "rmse_lkr", "r2", "selected_for_demo",
        "dataset1_validation_cutoff", "dataset2_test_cutoff",
    ]]
    results = pd.concat([results, strategy_results[results.columns]], ignore_index=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)
    coverage.to_csv(MAKE_MODEL_COVERAGE_PATH, index=False)
    pd.concat(selected_predictions, ignore_index=True).to_csv(PREDICTIONS_PATH, index=False)
    pd.concat(all_model_predictions, ignore_index=True).to_csv(
        ALL_MODEL_PREDICTIONS_PATH, index=False
    )
    print("\nDataset 2 chronological test results:")
    print(
        results.loc[results["evaluation"] == TEST_EVALUATION]
        .sort_values("mae_lkr")
        .to_string(index=False, float_format=lambda value: f"{value:,.4f}")
    )
    print(f"\nSaved consolidated results: {RESULTS_PATH.relative_to(ROOT)}")
    print(f"Saved make-model split coverage: {MAKE_MODEL_COVERAGE_PATH.relative_to(ROOT)}")
    print(f"Saved selected-model evaluation rows: {PREDICTIONS_PATH.relative_to(ROOT)}")
    print(f"Saved all-model latest-period predictions: {ALL_MODEL_PREDICTIONS_PATH.relative_to(ROOT)}")
    print(f"Saved final model: {FINAL_MODEL_PATH.relative_to(ROOT)}")
    print("Dataset 2 scores use the adopted x100,000 price conversion.")


def refresh_selected_outputs() -> None:
    """Refit the configured final model and save its listing-level predictions."""
    results = pd.read_csv(RESULTS_PATH)
    cv = results.loc[
        results["evaluation"].eq("Combined forward-chaining CV mean (5 folds)")
        & results["model"].ne("Median baseline")
    ]
    winner = cv.sort_values("mae_lkr").iloc[0]
    model_name = SELECTED_MODEL
    configuration = SELECTED_CONFIGURATION
    selected_cv = cv.loc[
        cv["model"].eq(model_name) & cv["configuration"].eq(configuration)
    ].iloc[0]
    print(
        f"Configured final model: {model_name} / {configuration}; "
        f"forward-CV MAE {selected_cv['mae_lkr']:,.0f} LKR "
        f"(lowest CV MAE: {winner['model']} / {winner['configuration']}, "
        f"{winner['mae_lkr']:,.0f} LKR)."
    )

    data = add_make_model(pd.read_csv(DATA_PATH, parse_dates=["listing_date"]))
    data["listing_date"] = pd.to_datetime(data["listing_date"], utc=True)
    d1_train, d1_validation, _ = split_dataset1(data)
    d2_early, d2_test, _ = split_dataset2(data)
    development = pd.concat([data.loc[data["market_period"] == "earlier"], d2_early])
    output_rows = []
    all_test_rows = []

    def predict_split(evaluation, fold, training, scored):
        fitted = fit_model(model_name, configuration, training)
        prediction = predict_model(model_name, configuration, fitted, scored)
        output_rows.append(pd.DataFrame({
            "model": model_name,
            "configuration": configuration,
            "evaluation": evaluation,
            "fold": fold,
            "row_id": scored.index.to_numpy(),
            "listing_date": scored["listing_date"].dt.strftime("%Y-%m-%d").to_numpy(),
            "dataset": scored["dataset"].to_numpy(),
            "actual_lkr": scored[TARGET].to_numpy(),
            "predicted_lkr": prediction,
        }))
        if evaluation == TEST_EVALUATION:
            all_test_rows.append(pd.DataFrame({
                "model": model_name,
                "configuration": configuration,
                "evaluation": evaluation,
                "row_id": scored.index.to_numpy(),
                "listing_date": scored["listing_date"].dt.strftime("%Y-%m-%d").to_numpy(),
                "dataset": scored["dataset"].to_numpy(),
                "actual_lkr": scored[TARGET].to_numpy(),
                "predicted_lkr": prediction,
            }))
        return fitted

    predict_split("Dataset 1 chronological validation", "", d1_train, d1_validation)
    for fold, training, scored in split_development_folds(development):
        predict_split(f"Combined forward-chaining CV fold {fold}", fold, training, scored)
    evaluation_model = predict_split(
        TEST_EVALUATION, "", development, d2_test
    )
    for candidate, *_ in estimators():
        candidate_configuration = SELECTED_CONFIGURATION
        if candidate == model_name:
            continue
        fitted = fit_model(candidate, candidate_configuration, development)
        prediction = predict_model(candidate, candidate_configuration, fitted, d2_test)
        all_test_rows.append(pd.DataFrame({
            "model": candidate,
            "configuration": candidate_configuration,
            "evaluation": TEST_EVALUATION,
            "row_id": d2_test.index.to_numpy(),
            "listing_date": d2_test["listing_date"].dt.strftime("%Y-%m-%d").to_numpy(),
            "dataset": d2_test["dataset"].to_numpy(),
            "actual_lkr": d2_test[TARGET].to_numpy(),
            "predicted_lkr": prediction,
        }))
    # Calibrate the interactive demo on out-of-fold predictions from the same
    # full-history population used to fit its final estimator. Each row is
    # predicted by an expanding-window model that did not train on that row.
    for fold, training, scored in split_development_folds(data):
        predict_split(
            "Full-history forward-chaining OOF (demo cutoff calibration)",
            fold,
            training,
            scored,
        )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(evaluation_model, EVALUATION_MODEL_PATH)
    joblib.dump(fit_model(model_name, configuration, data), FINAL_MODEL_PATH)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(output_rows, ignore_index=True).to_csv(PREDICTIONS_PATH, index=False)
    pd.concat(all_test_rows, ignore_index=True).to_csv(
        ALL_MODEL_PREDICTIONS_PATH, index=False
    )
    results["selected_for_demo"] = (
        results["model"].eq(model_name) & results["configuration"].eq(configuration)
    )
    results.to_csv(RESULTS_PATH, index=False)
    print(f"Refreshed selected-model predictions and artifacts under {RESULT_DIR.relative_to(ROOT)}.")


def refresh_make_model_strategy_results(model_names=None) -> None:
    """Recalculate only the make/model support experiment and refresh its rows."""
    data = add_make_model(pd.read_csv(DATA_PATH, parse_dates=["listing_date"]))
    data["listing_date"] = pd.to_datetime(data["listing_date"], utc=True)
    _, _, d1_cutoff = split_dataset1(data)
    d2_early, d2_test, d2_cutoff = split_dataset2(data)
    candidates = None
    if model_names:
        candidates = [
            (name, configuration)
            for name in model_names
            for configuration in FEATURE_CONFIGURATIONS
        ]
    strategy_results = evaluate_make_model_strategies(
        data, d2_early, d2_test, d1_cutoff, d2_cutoff, candidates,
    )
    results = pd.read_csv(RESULTS_PATH)
    if "training_strategy" not in results:
        results["training_strategy"] = "Standard model evaluation"
    strategy_names = set(strategy_results["training_strategy"])
    if model_names:
        replace_rows = (
            results["training_strategy"].isin(strategy_names)
            & results["model"].isin(model_names)
        )
        results = results.loc[~replace_rows]
    else:
        results = results.loc[~results["training_strategy"].isin(strategy_names)]
    results = pd.concat([results, strategy_results[results.columns]], ignore_index=True)
    results.to_csv(RESULTS_PATH, index=False)
    print(f"Updated make/model strategy rows in {RESULTS_PATH.relative_to(ROOT)}.")


def refresh_full_dataset2_comparison() -> None:
    """Refresh the separate Dataset 1-to-full-Dataset 2 comparison only."""
    data = add_make_model(pd.read_csv(DATA_PATH, parse_dates=["listing_date"]))
    data["listing_date"] = pd.to_datetime(data["listing_date"], utc=True)
    _, _, d1_cutoff = split_dataset1(data)
    _, _, d2_cutoff = split_dataset2(data)
    candidate_names = [model[0] for model in estimators()]
    comparison = evaluate_full_dataset2_comparison(data, candidate_names)
    comparison["training_strategy"] = "Standard model evaluation"
    comparison["selected_for_demo"] = (
        comparison["model"].eq(SELECTED_MODEL)
        & comparison["configuration"].eq(SELECTED_CONFIGURATION)
    )
    comparison["dataset1_validation_cutoff"] = str(pd.Timestamp(d1_cutoff).date())
    comparison["dataset2_test_cutoff"] = str(pd.Timestamp(d2_cutoff).date())

    results = pd.read_csv(RESULTS_PATH)
    results = results.loc[results["evaluation"].ne(FULL_D2_EVALUATION)]
    results = pd.concat([results, comparison[results.columns]], ignore_index=True)
    results.to_csv(RESULTS_PATH, index=False)
    print(
        f"Updated {len(comparison)} full-Dataset-2 comparison rows in "
        f"{RESULTS_PATH.relative_to(ROOT)}."
    )


def evaluate_additional_model_variants() -> None:
    """Evaluate only the added encodings and retain existing model results."""
    data = pd.read_csv(DATA_PATH, parse_dates=["listing_date"])
    data["listing_date"] = pd.to_datetime(data["listing_date"], utc=True)
    data = add_make_model(data)
    d1_train, d1_validation, d1_cutoff = split_dataset1(data)
    d2_early, d2_test, d2_cutoff = split_dataset2(data)
    development = pd.concat([
        data.loc[data["market_period"] == "earlier"], d2_early,
    ]).sort_values("listing_date")
    names = [
        "XGBoost depth 8 (make-model target encoding)",
        "CatBoost separate make/model",
    ]
    rows = []
    for configuration in FEATURE_CONFIGURATIONS:
        for name in names:
            print(f"Fit {configuration} / {name}: Dataset 1 validation", flush=True)
            fitted = fit_model(name, configuration, d1_train)
            prediction = predict_model(name, configuration, fitted, d1_validation)
            record_score(rows, configuration, name,
                         "Dataset 1 chronological validation", None,
                         d1_train, d1_validation, prediction)
    for fold, training, scored in split_development_folds(development):
        for configuration in FEATURE_CONFIGURATIONS:
            for name in names:
                print(f"Fit {configuration} / {name}: forward CV fold {fold}", flush=True)
                fitted = fit_model(name, configuration, training)
                prediction = predict_model(name, configuration, fitted, scored)
                record_score(rows, configuration, name,
                             f"Combined forward-chaining CV fold {fold}", fold,
                             training, scored, prediction)
    for configuration in FEATURE_CONFIGURATIONS:
        for name in names:
            print(f"Fit {configuration} / {name}: latest Dataset 2 test", flush=True)
            fitted = fit_model(name, configuration, development)
            prediction = predict_model(name, configuration, fitted, d2_test)
            record_score(rows, configuration, name, TEST_EVALUATION, None,
                         development, d2_test, prediction)
    rows.extend(evaluate_full_dataset2_comparison(data, names).to_dict("records"))
    added = add_cv_means(pd.DataFrame(rows))
    added["training_strategy"] = "Standard model evaluation"
    added["selected_for_demo"] = False
    added["dataset1_validation_cutoff"] = str(pd.Timestamp(d1_cutoff).date())
    added["dataset2_test_cutoff"] = str(pd.Timestamp(d2_cutoff).date())
    existing = pd.read_csv(RESULTS_PATH)
    existing = existing.loc[~existing["model"].isin(names)]
    combined = pd.concat([existing, added[existing.columns]], ignore_index=True)
    combined.to_csv(RESULTS_PATH, index=False)
    print(f"Appended {len(added)} rows; existing model results retained.")


if __name__ == "__main__":
    if "--additional-model-variants" in sys.argv:
        evaluate_additional_model_variants()
    elif "--refresh-selected" in sys.argv:
        refresh_selected_outputs()
    elif "--make-model-strategies" in sys.argv:
        refresh_make_model_strategy_results()
    elif "--make-model-strategies-xgb" in sys.argv:
        refresh_make_model_strategy_results([
            "XGBoost depth 8 (make-model target encoding)",
        ])
    elif "--full-dataset2-comparison" in sys.argv:
        refresh_full_dataset2_comparison()
    else:
        main()
