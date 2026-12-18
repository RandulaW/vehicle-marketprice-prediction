# Project instructions

## Research purpose

Estimate asking prices for used vehicles in Sri Lanka and identify listings whose prices differ substantially from model estimates. Price flags are review signals, not proof of fraud. Read `readme_info.md` before changing the project; it records current decisions, results and reproduction steps. The notebook and scripts are the implementation source of truth.

## Decisions to preserve

- Dataset 2 uses the approved working conversion `price_lkr = price_original * 100,000`. Keep `price_original` unchanged and describe Dataset 2 findings as conditional on this unverified source-unit assumption.
- Dataset 1 and Dataset 2 cover separate, short periods. Do not imply a continuous time series or claim market-factor causality.
- Model configurations are vehicle-only and vehicle plus listing-month USD/LKR. Import-policy labels and DMT transfer counts are context-only, excluded from model inputs.
- Current final demo selection: Random Forest with combined make-model target encoding and USD/LKR context. This was selected after reviewing all evaluation variants, prioritizing MAE on the latest Dataset 2 period because the intended use is later-period listing estimates when earlier Dataset 2 examples are available. It does not win every metric or split: XGBoost depth 8 with USD/LKR has the lowest forward-CV MAE and best latest-20% RMSE/R²; ordinary Random Forest with USD/LKR has the lowest MAE on the full-Dataset-2 comparison. Because the latest-20% result informed selection, treat it as selection evidence rather than an independent final test; report this limitation. The demo loads saved make-model-specific residual cutoffs calibrated from full-history forward-chaining OOF predictions when a pair has at least 200 OOF rows, with a saved global fallback for smaller or unseen pairs. Evaluation cutoff rows remain separate.
- Rare make-model groups remain included; do not filter them without new evidence and a documented experiment. No separate per-make/model estimators are used.
- Price outliers are research-relevant. Remove only records that meet justified data-quality rules, not solely because they are statistically unusual.
- Relative price flags and LOF profile flags are separate signals. SHAP explains predictions only.
- There are no verified anomaly labels. Do not report precision, recall or F1 as measured anomaly performance.
- VIF and permutation importance are diagnostics. The current feature list is not selected automatically from either result.

## Data and file handling

- Raw files are `data/raw/vehicles.csv` and `data/raw/car_price_dataset.csv`; they are excluded from Git. Do not add large source datasets or private files to the repository.
- The notebook `notebooks/data_cleaning_&_EDA.ipynb` writes cleaned data to `data/processed/`. Preserve its existing sections, analysis and saved outputs; edit it only for a requested purpose.
- Generated tables, figures, fitted models and executed notebook copies belong under `outputs/`. Keep the consolidated current outputs. Remove superseded outputs only when the user explicitly requests cleanup, and verify that replacement outputs exist first.
- Do not scrape listings unless the user has approved it and source terms allow the intended use.

## Canonical workflow

From the repository root, `python run_project.py` executes the notebook to a separate copy and then runs data preparation, one consolidated model evaluation, selected-model diagnostics, anomaly review, SHAP and figure generation. It requires both raw CSVs and packages in `requirements.txt`. The optional CLI and Streamlit vehicle demo run separately.

Important files:

- `src/data_preparation/`: cleaned-data checks, common table preparation, market context and joins.
- `src/modeling/`: shared model workflow, consolidated evaluation and tuning.
- `src/diagnostics/`: feature diagnostics, anomaly review and SHAP explanations.
- `src/visualization/`: result figures and the separate, locally ignored cutoff explainer.
- `src/apps/`: shared vehicle-check service and optional CLI/Streamlit demos.

## Working style

- Inspect the notebook, data, current outputs and `readme_info.md` before rerunning work.
- Prevent leakage: fit imputers, encoders and scalers using training rows only.
- Keep code readable, comments brief and natural, and paths reproducible.
- Preserve established names and structure unless a change is necessary for the requested task.
- When the user is running notebook cells interactively, provide one step at a time and wait for their output.
- Keep replies concise; do not invent results or source facts.
