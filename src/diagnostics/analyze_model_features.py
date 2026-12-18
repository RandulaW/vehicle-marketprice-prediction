"""Review selected-model feature importance and numeric collinearity."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.modeling.model_workflow import (
    DATA_PATH, EVALUATION_MODEL_PATH, NUMERIC_FEATURES, SELECTED_CONFIGURATION,
    SELECTED_MODEL, TARGET, add_make_model, model_approach, model_features, split_dataset2,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "results" / "feature_diagnostics"
IMPORTANCE_PATH = OUTPUT_DIR / "feature_permutation_importance.csv"
VIF_PATH = OUTPUT_DIR / "numeric_feature_vif.csv"
CORRELATION_PATH = OUTPUT_DIR / "feature_collinearity.csv"


def main() -> None:
    data = add_make_model(pd.read_csv(DATA_PATH, parse_dates=["listing_date"]))
    data["listing_date"] = pd.to_datetime(data["listing_date"], utc=True)
    d2_early, test, _ = split_dataset2(data)
    training = pd.concat([data.loc[data["market_period"] == "earlier"], d2_early])
    model = joblib.load(EVALUATION_MODEL_PATH)
    numeric, categories = model_features(SELECTED_CONFIGURATION, model_approach(SELECTED_MODEL))
    features = numeric + categories
    result = permutation_importance(
        model, test[features], test[TARGET], scoring="neg_mean_absolute_error",
        n_repeats=5, random_state=42, n_jobs=1,
    )
    importance = pd.DataFrame({
        "model": SELECTED_MODEL,
        "configuration": SELECTED_CONFIGURATION,
        "evaluation": "Dataset 2 later-period test (latest 20% dates)",
        "feature": features,
        "mae_increase_lkr": result.importances_mean,
        "mae_increase_std_lkr": result.importances_std,
    }).sort_values("mae_increase_lkr", ascending=False)

    numeric_data = SimpleImputer(strategy="median").fit_transform(training[NUMERIC_FEATURES + ["usd_lkr_monthly_average"]])
    numeric_columns = NUMERIC_FEATURES + ["usd_lkr_monthly_average"]
    design = pd.DataFrame(numeric_data, columns=numeric_columns)
    vif_design = sm.add_constant(design, has_constant="add")
    vif = pd.DataFrame({
        "feature": numeric_columns,
        "vif": [variance_inflation_factor(vif_design.to_numpy(), index + 1) for index in range(len(numeric_columns))],
        "complete_training_rows": len(design),
    })
    corr = design.corr(method="pearson").rename_axis("feature").reset_index().melt(
        id_vars="feature", var_name="other_feature", value_name="correlation"
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    importance.to_csv(IMPORTANCE_PATH, index=False)
    vif.to_csv(VIF_PATH, index=False)
    corr.to_csv(CORRELATION_PATH, index=False)
    print("Selected-model permutation importance (MAE increase, LKR):")
    print(importance.to_string(index=False, float_format=lambda value: f"{value:,.2f}"))
    print("\nNumeric feature VIF:")
    print(vif.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Saved feature diagnostics under {OUTPUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
