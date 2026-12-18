# Project notes and reproduction guide

**Research topic:** Explainable machine learning for used-vehicle asking-price review in Sri Lanka
**Last updated:** 18 December 2026

This file summarizes the implemented workflow and current outputs. The notebook and Python source are the implementation source of truth.

## Research purpose and limits

The project estimates used-vehicle asking prices and identifies listings whose asking prices differ substantially from estimates. Price flags are prompts for manual review, not proof of fraud or incorrect pricing. LOF identifies unusual combinations of vehicle age, engine capacity and mileage. SHAP explains model estimates; it does not detect anomalies or explain why a seller chose a price.

Dataset 1 and Dataset 2 cover separate, short periods. Do not describe them as a continuous time series or make causal claims about exchange rates or other market conditions. Dataset 2 uses the project-approved working conversion `price_lkr = price_original * 100,000`; its source does not independently document this unit, so all Dataset 2 results are conditional on that assumption. Keep `price_original` unchanged.

There are no verified anomaly labels. Do not report precision, recall or F1 as measured anomaly-detection performance. Price outliers are relevant to this research and should not be removed solely for being statistically unusual. DMT transfer counts and import-policy labels are retained as context only; they are not model inputs. USD/LKR is the only market-context model feature.

## Data preparation and features

Raw files are `data/raw/vehicles.csv` and `data/raw/car_price_dataset.csv`; they are not tracked in Git. The notebook `notebooks/data_cleaning_&_EDA.ipynb` cleans and explores both sources. It saves cleaned tables under `data/processed/`. Dataset 1 has 258,888 original rows, 48,293 car-category rows, and 47,958 cleaned rows. Dataset 2 has 9,788 original rows and 9,788 cleaned rows; the notebook's checks removed no rows. `src/data_preparation/prepare_model_data.py` harmonizes shared fields, derives vehicle age and creates `common_vehicle_model_data.csv`; `src/data_preparation/integrate_market_context.py` joins monthly context and creates `vehicle_market_model_data.csv`.

The modelling target is `price_lkr`. Numeric vehicle inputs are vehicle age, engine capacity and mileage. Categorical vehicle inputs are make, model, transmission, fuel type and condition. The market-aware configuration adds monthly USD/LKR. A combined make-model field is derived for the target-encoding comparison. The model workflow compares vehicle-only and vehicle-plus-exchange-rate configurations; it excludes import-policy categories and DMT counts from model inputs.

Preprocessing is fit inside each training pipeline. Numeric gaps use median imputation; category gaps use most-frequent imputation. Random Forest and XGBoost candidates one-hot encode the standard categorical inputs; their combined make-model variants target-encode that derived field within the training pipeline. CatBoost handles its categorical inputs natively. Linear candidates scale numeric values. No global preprocessing is fit before temporal splits.

## Evaluation and selected model

`src/modeling/final_model_evaluation.py` writes one consolidated table: `outputs/results/model_evaluation/model_evaluation_results.csv`. It contains a feature-free median baseline and ten candidate variants: Linear Regression, Ridge and their log-target versions; one-hot and combined make-model target-encoded Random Forest; one-hot and combined make-model target-encoded XGBoost; and CatBoost with separate make/model or combined make-model handling. Results include Dataset 1 chronological validation, five expanding-window forward-chaining folds and their mean on the development period, a supplementary Dataset 1-training-to-full-Dataset-2 comparison, and the latest 20% of Dataset 2 dates. The full-Dataset-2 comparison trains only on Dataset 1 and differs from the latest-20%-date test. The table includes split sizes/dates and MAE, RMSE and R-squared; selected demo variants are marked in `selected_for_demo`.

The same evaluation script writes `make_model_split_coverage.csv`. For each principal split and forward-CV fold, it records distinct make-model pairs in training and evaluation, plus evaluation rows and pairs seen or unseen in that fold's training data. It also records the existing 30-row training-support experiment. This is a coverage diagnostic, not a separate model score or a rule for removing rare pairs.

`src/visualization/plot_model_results.py` writes `outputs/results/data_diagnostics/period_feature_summary.csv` with the means and row counts for the four periods shown in `dataset_period_distribution_comparison.png`. The figure is read back from this CSV, keeping its plotted values traceable to the saved table; the CSV does not include the unplotted full-Dataset-2 aggregate.

`src/modeling/tune_selected_models.py` compares Random Forest leaf sizes, XGBoost depths and CatBoost depths using the same five combined-development forward-chaining folds. It saves fold scores and per-setting means in `outputs/results/model_evaluation/hyperparameter_tuning_results.csv`; the latest 20% of Dataset 2 is not used to tune. `hyperparameter_tuning_comparison.png` shows mean MAE and fold-to-fold standard deviation for each setting. The lowest-mean setting within each family is marked in the tuning table and plot; this setting comparison is reported separately from the main model-comparison table.

Dataset 1 validation uses its first 80% of distinct dates for training and last 20% for validation (38,910 / 9,048 rows). Dataset 2 is split by distinct dates: its earlier 80% (5,706 rows) is added to all Dataset 1 rows, giving a 53,664-row development pool; its latest 20% (4,082 rows, 24 January–5 February 2025) is evaluated as the later-period test. Five forward-chaining folds on the development pool are used for model selection. The selected model is then refit on the development pool for the test prediction artifact; a separate demo model is fitted on the complete combined table after evaluation.

The additional Dataset 1-training-to-full-Dataset-2 comparison uses 47,958 Dataset 1 training listings and all 9,788 Dataset 2 listings for evaluation. It is a separate-period benchmark for a Dataset 1-only training setup. Its scores are not used to select the model, and they should not be compared as if they used the same training and test rows as the current development/latest-20% test protocol.

**Final demo selection:** Random Forest with combined make-model target encoding and USD/LKR. Selection followed review of all variants and evaluation setups, prioritising MAE on the latest 20% of Dataset 2 dates for the intended later-period use case. On this evaluation (53,664 training rows; 4,082 evaluation rows), it has MAE LKR 697,750, RMSE LKR 1.600m and R-squared 0.870. It is not a universal metric winner: XGBoost depth 8 with USD/LKR has the lowest five-fold forward-CV MAE (LKR 1.077m), and lowest latest-20% RMSE (LKR 1.524m) and highest R-squared (0.882). Ordinary Random Forest with USD/LKR has the lowest MAE (LKR 1.582m) on the supplementary Dataset 1-training-to-full-Dataset-2 comparison. Because latest-20% results informed selection, they are selection evidence rather than an independent final test. Results remain conditional on Dataset 2 price conversion and the short, separate periods; independent later-period data are needed for confirmation.

The selected final estimator is a single global model, not a separate estimator for each make-model group. Rare groups are retained; the exploratory minimum-support filter did not improve all methods consistently. No sample-specific model training is performed. See the one consolidated results table for all candidate scores and folds.

## Feature diagnostics, anomaly review and SHAP

`src/diagnostics/analyze_model_features.py` evaluates the selected model using Dataset 2 permutation importance and computes VIF/correlation for the numeric development features. These are diagnostics, not automatic feature-selection rules. The latest outputs are in `outputs/results/feature_diagnostics/`.

`src/diagnostics/analyze_price_anomalies.py` produces two separate review signals from the selected model:

- **Price deviation:** relative deviation is `actual_lkr / predicted_lkr - 1`. For each evaluation and the demo, the 2.5th and 97.5th percentile cutoffs use out-of-fold deviations for the same make-model when at least 200 calibration rows are available. Smaller or unseen groups use that purpose's global fallback cutoffs. Dataset 1 validation uses pre-validation OOF dates; the Dataset 2 later-period test uses all development-period OOF deviations; the demo uses full-history OOF deviations. Flags outside the selected limits are candidates for review.
- **Vehicle profile:** LOF uses age, engine capacity and mileage only; price is excluded. It compares a listing with the same make-model when the training group has at least 100 listings, and otherwise falls back to the global training profile.

The evaluation calibration pools remain separate and are used only for their matching listings. `residual_thresholds.csv` stores a global fallback and supported make-model rows for each evaluation purpose, including `purpose=demo`. The demo loads its own rows from full-history forward-chaining OOF predictions; it does not rerun CV for an input. Each calibration prediction is out of fold. These conditional cutoffs make price flags relative to a make-model's historical model errors when support is sufficient, while rare groups retain a global fallback.

The updated selected-Random-Forest summary reports 190 low and 270 high price flags on Dataset 1 validation, and 80 low and 129 high flags on the Dataset 2 latest-20%-of-dates evaluation. LOF reports 520 and 286 unusual profiles respectively. These counts are review signals, not validated detection accuracy; there are no verified anomaly labels.

`src/diagnostics/explain_model_predictions.py` uses TreeSHAP with the selected Random Forest to explain 50 sampled Dataset 2 estimates and selected local examples. When a make-model has at least 100 development listings, its background is 20 sampled listings from that pair; smaller groups use a global background. Signed contributions add to that background's reference prediction to reconstruct the estimate. Global importance summarizes mean absolute contributions across the 50 listings, using pair-specific references where supported and global fallback otherwise. The interactive demo selects a background for each submitted make-model using the same rule and computes fresh contributions for that input; it does not reuse saved Dataset 2 local explanations.

## Main output files and figures

- `outputs/results/model_evaluation/model_evaluation_results.csv` — one table for all model/configuration/evaluation rows, folds and metrics.
- `outputs/results/model_evaluation/make_model_split_coverage.csv` — distinct make-model counts and seen/unseen evaluation coverage for temporal splits and CV folds.
- `outputs/results/data_diagnostics/period_feature_summary.csv` — period means and row counts used directly to draw the period comparison figure.
- `outputs/results/model_evaluation/selected_model_evaluation_predictions.csv` — selected-model evaluation predictions plus full-history OOF predictions used only for demo cutoff calibration.
- `outputs/results/model_evaluation/dataset2_latest20_all_model_predictions.csv` — all ten model variants' predictions on the identical Dataset 2 latest-period listings, using the vehicle + USD/LKR configuration.
- `outputs/results/anomaly_detection/residual_thresholds.csv`, `anomaly_detection_summary.csv`, and `price_anomaly_candidates.csv` — calibration limits, counts and listing-level review signals.
- `outputs/results/feature_diagnostics/` — selected-model permutation importance, VIF and numeric correlations.
- `outputs/results/shap/` — global and local prediction explanations.
- `outputs/figures/model_metrics_comparison.png` — MAE, RMSE and R² across Dataset 1 validation, forward CV, the Dataset 1-to-full-Dataset-2 comparison, and the latest-20%-of-Dataset-2 test.
- `outputs/figures/mae_across_evaluations.png` — model MAE lines across the four evaluation setups; the splits differ in training data as well as evaluation period.
- `outputs/figures/hyperparameter_tuning_comparison.png` — forward-CV MAE means and fold variation across the tested tree settings.
- `outputs/figures/all_models_dataset2_actual_vs_predicted.png` — 4–4–2 actual-versus-predicted panels for all ten model variants on the same 4,082 latest-period listings. Axes focus on LKR 0–30m for readability; values outside that range are clipped, while evaluation metrics use all listings and the full price range.
- `outputs/figures/anomaly_detection_comparison.png`, `selected_model_feature_diagnostics.png`, `shap_model_explanations.png`, and `dataset_period_distribution_comparison.png` — review signals, feature checks, explanations and the Dataset 1 / Dataset 2 period subsets.
- `outputs/figures/project_architecture_overview.png` - manually maintained project-flow diagram.
- `outputs/figures/oof_cutoff_calibration_explainer.png` - explanatory figure produced by separate, locally ignored `src/visualization/plot_oof_cutoff_calibration_explainer.py`; it is not part of `run_project.py` or a model-result dependency.

## Reproduction and interactive demos

Place both raw CSV files under `data/raw/`, install `requirements.txt`, activate the project environment, then run from the repository root:

```powershell
python run_project.py
```

The runner executes the cleaning/EDA notebook to a separate copy, prepares the common and market-aware tables, evaluates candidate models on the stated splits, fits the configured final demo model, generates its full-history OOF calibration predictions, and creates diagnostics, anomaly/SHAP outputs and analytical figures. The architecture and cutoff-calibration diagrams are maintained separately and are not generated by `run_project.py`. Model choice follows the documented comparison across splits, not automatically the forward-CV MAE winner. The runner does not launch either interactive app.

Python source is grouped by the project stages: `src/data_preparation/`, `src/modeling/`, `src/diagnostics/`, `src/visualization/` and `src/apps/`. The shared model definitions live in `src/modeling/model_workflow.py`; the notebook remains the cleaning/EDA stage.

Run a terminal vehicle check:

```powershell
python src/apps/sample_vehicle_check.py
```

Run the Streamlit vehicle-check demo:

```powershell
python -m streamlit run src/apps/vehicle_check_app.py
```

The sample check uses the final selected model trained on the complete combined table and looks up the saved monthly USD/LKR context. It loads make-model-specific demo cutoffs from full-history forward-chaining OOF deviations when a pair has at least 200 calibration rows, and otherwise uses the global fallback cutoffs. It also compares age, engine capacity and mileage with that make-model's profile when at least 100 training listings are available; otherwise it uses the global LOF detector. The SHAP reference uses 20 rows from the same make-model when at least 100 training listings are available and a global background otherwise. Each OOF prediction is generated by an expanding-window model that did not train on that listing. The demo displays a coverage note if the chosen month has no vehicle listings in training, even when monthly USD/LKR context is available. The saved exchange-rate series currently extends to September 2026, but vehicle listings end in February 2025; rate availability does not validate predictions for later listing months. The final model has more training data than each OOF fold model, so the calibration is an empirical approximation rather than a guarantee of equal error distributions. Inputs outside the observed vehicle-data periods are outside the tested temporal range.

The evaluation cutoffs remain distinct: Dataset 1 validation uses pre-validation development OOF deviations; the latest-20%-of-Dataset-2 evaluation uses development-period OOF deviations. Neither evaluation calibration pool is reused for the demo. `residual_thresholds.csv` stores global fallback and supported make-model thresholds for each purpose; the demo selects its `purpose=demo` row for the input pair or its global fallback.

## Reproduction on another computer

Raw datasets and generated outputs are excluded from Git. Copy `vehicles.csv` and `car_price_dataset.csv` into `data/raw/`, create/activate a virtual environment, install `requirements.txt`, and run `python run_project.py`. Do not add private or large source datasets to Git.
