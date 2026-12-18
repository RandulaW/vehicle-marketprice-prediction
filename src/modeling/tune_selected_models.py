"""Compare selected tree-model settings with combined forward-chaining CV."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.modeling.model_workflow import (
    DATA_PATH,
    SELECTED_CONFIGURATION,
    TARGET,
    add_make_model,
    fit_model,
    predict_model,
    split_development_folds,
    split_dataset2,
)


ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = ROOT / "outputs" / "results" / "model_evaluation" / "hyperparameter_tuning_results.csv"
DEVELOPMENT_EVALUATION = "Combined forward-chaining CV mean (5 folds)"


def get_candidates() -> list[dict]:
    """Vary one tree-complexity setting at a time, keeping other parameters fixed."""
    candidates = []
    for model, model_name in [
        ("Random Forest (one-hot)", "Random Forest"),
        ("Random Forest (make-model target encoding)", "Random Forest (make-model target encoding)"),
    ]:
        for leaf_size in (2, 5, 10):
            candidates.append({
                "model": model,
                "model_name": model_name,
                "parameter": "min_samples_leaf",
                "value": leaf_size,
                "setting": f"min_samples_leaf={leaf_size}",
                "estimator_parameters": {"min_samples_leaf": leaf_size},
            })
    for depth in (3, 6, 8):
        candidates.append({
            "model": "XGBoost",
            "model_name": "XGBoost depth 8",
            "parameter": "max_depth",
            "value": depth,
            "setting": f"max_depth={depth}",
            "estimator_parameters": {"max_depth": depth},
        })
        candidates.append({
            "model": "XGBoost (make-model target encoding)",
            "model_name": "XGBoost depth 8 (make-model target encoding)",
            "parameter": "max_depth",
            "value": depth,
            "setting": f"max_depth={depth}",
            "estimator_parameters": {"max_depth": depth},
        })
    for depth in (4, 6, 8):
        candidates.append({
            "model": "CatBoost make-model",
            "model_name": "CatBoost make-model",
            "parameter": "depth",
            "value": depth,
            "setting": f"depth={depth}",
            "estimator_parameters": {"depth": depth},
        })
        candidates.append({
            "model": "CatBoost separate make/model",
            "model_name": "CatBoost separate make/model",
            "parameter": "depth",
            "value": depth,
            "setting": f"depth={depth}",
            "estimator_parameters": {"depth": depth},
        })
    return candidates


def evaluate_candidates(data: pd.DataFrame) -> pd.DataFrame:
    d2_early, _, _ = split_dataset2(data)
    development = pd.concat([
        data.loc[data["market_period"].eq("earlier")], d2_early,
    ]).sort_values("listing_date")
    rows = []
    candidates = get_candidates()

    for fold, training, validation in split_development_folds(development):
        for candidate in candidates:
            print(
                f"CV fold {fold}/5: {candidate['model']} / {candidate['setting']}",
                flush=True,
            )
            model = fit_model(
                candidate["model_name"],
                SELECTED_CONFIGURATION,
                training,
                estimator_parameters=candidate["estimator_parameters"],
            )
            prediction = predict_model(
                candidate["model_name"],
                SELECTED_CONFIGURATION,
                model,
                validation,
            )
            rows.append({
                "result_type": "fold",
                "model": candidate["model"],
                "configuration": SELECTED_CONFIGURATION,
                "setting": candidate["setting"],
                "parameter": candidate["parameter"],
                "value": candidate["value"],
                "evaluation": f"Combined forward-chaining CV fold {fold}",
                "fold": fold,
                "training_rows": len(training),
                "evaluation_rows": len(validation),
                "evaluation_start": validation["listing_date"].min().date(),
                "evaluation_end": validation["listing_date"].max().date(),
                "mae_lkr": mean_absolute_error(validation[TARGET], prediction),
                "rmse_lkr": np.sqrt(mean_squared_error(validation[TARGET], prediction)),
                "r2": r2_score(validation[TARGET], prediction),
                "mae_std_lkr": np.nan,
                "best_setting_for_model": False,
            })

    fold_results = pd.DataFrame(rows)
    group_columns = ["model", "configuration", "setting", "parameter", "value"]
    summary = fold_results.groupby(group_columns, as_index=False).agg(
        training_rows=("training_rows", "mean"),
        evaluation_rows=("evaluation_rows", "sum"),
        evaluation_start=("evaluation_start", "min"),
        evaluation_end=("evaluation_end", "max"),
        mae_lkr=("mae_lkr", "mean"),
        rmse_lkr=("rmse_lkr", "mean"),
        r2=("r2", "mean"),
        mae_std_lkr=("mae_lkr", "std"),
    )
    summary["result_type"] = "cv_mean"
    summary["evaluation"] = DEVELOPMENT_EVALUATION
    summary["fold"] = "mean"
    summary["best_setting_for_model"] = summary["mae_lkr"].eq(
        summary.groupby("model")["mae_lkr"].transform("min")
    )
    summary = summary[fold_results.columns]
    return pd.concat([fold_results, summary], ignore_index=True)


def main() -> None:
    data = pd.read_csv(DATA_PATH, parse_dates=["listing_date"])
    data["listing_date"] = pd.to_datetime(data["listing_date"], utc=True)
    data = add_make_model(data)
    results = evaluate_candidates(data)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)

    means = results.loc[results["result_type"].eq("cv_mean")]
    print("\nBest setting per model by five-fold mean MAE:")
    print(
        means.loc[means["best_setting_for_model"]]
        .sort_values("mae_lkr")[["model", "setting", "mae_lkr", "rmse_lkr", "r2"]]
        .to_string(index=False, float_format=lambda value: f"{value:,.4f}")
    )
    print(f"\nSaved fold-level and mean CV results to {RESULTS_PATH.relative_to(ROOT)}")
    print("The latest 20% of Dataset 2 was not used for tuning.")


if __name__ == "__main__":
    main()
