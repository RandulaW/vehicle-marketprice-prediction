# An Explainable Machine Learning Framework for Detecting Abnormal Used-Car Asking Prices in Sri Lanka

**MSc Project Report – Working Draft**  
**Student:** Janindu Randula Weerasinghe  
**IIT Registration ID:** 20240448  
**RGU Registration ID:** 2417930  
**Supervisor:** Dr Alroy Mascrenghe  
**Award:** MSc [confirm official programme title]  
**Institution:** Robert Gordon University / Informatics Institute of Technology  
**Submission date:** [insert approved submission date]

> **Draft status:** This is an editable first report draft based on the current code, saved outputs, project proposal and coursework guidance. The author must verify every statement, add personal project-management and testing evidence, and revise the wording in their own voice. Follow the current coursework brief for acknowledgement and disclosure of generative-AI assistance. Do not submit this draft unchanged.

## Declaration

[Insert the declaration wording required by the current RGU/IIT submission template. Confirm whether a signed declaration page is required.]

## Abstract

This project developed a machine-learning workflow to estimate Sri Lankan used-car asking prices and flag listings whose prices differ substantially from model estimates. It also uses Local Outlier Factor (LOF) to flag unusual combinations of vehicle age, engine capacity and mileage, and SHAP to explain model predictions. These are review signals, not evidence of fraud or incorrect pricing.

The project combines two separate public datasets: 47,958 cleaned listings from the earlier period and 9,788 listings from the later period. Dataset 2 uses the working conversion `price_lkr = price_original × 100,000`; the publisher does not document this unit, so its results are conditional on that assumption. Models were assessed using Dataset 1 chronological validation, five-fold combined-period forward-chaining CV, and the latest 4,082 Dataset 2 listings as a later-period evaluation.

After reviewing model results across evaluation setups, the demo uses Random Forest with combined make-model target encoding and USD/LKR. Selection prioritised MAE on the latest Dataset 2 period: MAE LKR 0.698 million, RMSE LKR 1.600 million and R-squared 0.870. XGBoost depth 8 with USD/LKR had the lowest forward-CV MAE (LKR 1.077 million) and best latest-period RMSE/R-squared (LKR 1.524 million; 0.882), so no candidate won every measure. The selected model produced 72 low-price and 118 high-price review flags in the latest-period Dataset 2 evaluation; LOF identified 360 unusual vehicle profiles. These are review signals, not verified anomaly detections. The latest-period results informed selection and are not an independent final test.

**Keywords:** used-car prices; Sri Lanka; regression; anomaly detection; Local Outlier Factor; SHAP; temporal validation

## Acknowledgements

[Add acknowledgements in the student’s own words, if required.]

## Contents

[In Word, update the automatic table of contents field after editing.]

## List of figures and tables

[Generate automatically in Word after finalising captions.]

# Chapter 1 – Introduction

## 1.1 Background

Online vehicle advertisements expose buyers to many listings with different makes, models, ages, mileage, engine sizes, conditions and asking prices. A price estimate can support comparison, but it does not by itself show whether a particular advertisement departs substantially from what a model expects. A high deviation can arise from an unusual vehicle, an inaccurate listing, market change, model error or a genuine feature not captured in the available data. It should therefore be interpreted as a screening signal rather than a judgement about seller intent.

Sri Lankan work has applied machine learning to used-car price estimation (Jayadeera and Jayamanne, 2019; Basnayaka, 2023). The current project extends the price-estimation task to listing-level review signals and examines how a model trained on an earlier set performs on a separately collected later-period dataset. It uses asking prices from advertisements, not verified transaction prices. These are different targets: advertised prices may not equal final sale prices.

## 1.2 Problem statement

The project addresses the absence of a simple, data-driven way to compare a listing’s asking price with an estimated price derived from its recorded vehicle characteristics. A single absolute-price threshold would not account for differences between vehicle profiles. The implemented approach first predicts a price and then evaluates the relative residual. A complementary, price-independent LOF detector identifies unusual profiles based on age, engine capacity and mileage. The two signals answer different questions and are not interchangeable.

## 1.3 Aim and objectives

The aim, retained from the proposal, is to develop and evaluate an explainable machine-learning framework for estimating expected Sri Lankan used-car asking prices, identifying substantial deviations, and interpreting model predictions. A secondary aim is to examine transfer from an earlier to a later market period.

The operational objectives and current status are summarised below.

| Objective from proposal | Work completed / evidence | Status and qualification |
|---|---|---|
| Acquire and integrate listing datasets and relevant market context | Two cleaned public datasets; common table; monthly exchange-rate and policy context | Completed; Dataset 2 conversion remains a project assumption; periods are separate |
| Clean and prepare data | Notebook cleaning/EDA, common schema, vehicle age and category preparation | Completed with documented limitations; no make/model-specific year validation |
| Engineer features and avoid leakage | Vehicle age; train-only imputation, encoding and scaling within pipelines | Completed; no DMT transfer feature due missing monthly coverage |
| Compare expected-price models and feature configurations | Linear/Ridge/log-target variants, Random Forest, XGBoost and CatBoost; vehicle-only and exchange-rate configurations, including make-model encoding variants | Completed; model ranking differs by evaluation |
| Detect unusual asking prices and profiles | Out-of-fold residual thresholds plus LOF profile flags | Implemented; no verified labels to estimate detection accuracy |
| Explain model behaviour | Global and local SHAP explanations for the selected Random Forest | Prediction contributions are explained; SHAP does not explain the residual flag itself |
| Evaluate temporal transfer | Dataset 1 chronological validation and Dataset 2 later-period test | Completed as a two-dataset comparison, not a continuous time series or causal analysis |
| Document reproducible work and limitations | `run_project.py`, output tables, figures and this report draft | Reproducibility evidence exists; author must add project-specific testing/log evidence |

## 1.4 Research questions

**RQ1.** How accurately can machine-learning models estimate expected used-car asking prices in Sri Lanka from vehicle characteristics?  
**RQ2.** How effectively can residual-based and unsupervised anomaly-detection approaches identify and compare abnormal used-car asking-price listings?  
**RQ3.** Which characteristics contribute most strongly to abnormal-price detection, and how consistently does the framework identify abnormal listings in the later market period?

RQ3 is answered in a qualified way. SHAP describes contributions to estimated price, not the cause of a listing’s price residual. Dataset 2 flag rates differ substantially, but the lack of verified labels means the project cannot establish detection consistency or accuracy in the sense of true positives and false positives.

## 1.5 Scope and delimitations

The study covers cleaned passenger-car advertisements in two available datasets. Common vehicle inputs are vehicle age, engine capacity, mileage, make, model, transmission, fuel type and condition. A separate market-aware configuration adds listing-month USD/LKR average. Import-policy labels and DMT transfer counts remain context-only fields; the former has inadequate training support and the latter has incomplete coverage. Body type is unavailable as a common field. Location and equipment were not included.

Dataset 1 spans September 2022 to April 2023; Dataset 2 spans December 2024 to February 2025. Their gap and differing source collection mean they are treated as separate periods, not a continuous monthly series. Dataset 2’s target prices depend on the approved conversion assumption and should not be presented as independently verified currency values.

## 1.6 Contributions

The project delivers a reproducible workflow that connects price estimates, residual flags, LOF profile flags, SHAP explanations and saved evaluation results. It also documents the limits of using asking prices from separate datasets without verified anomaly labels.

# Chapter 2 – Literature Review

## 2.1 Used-vehicle price estimation

Used-vehicle price research commonly models price as a function of vehicle specifications, age and use, while comparing linear and non-linear methods. For Sri Lanka, Jayadeera and Jayamanne (2019) described a fair-price prediction system using supervised learning and local advertisement data. Basnayaka (2023) compared several regression algorithms on Sri Lankan used-car data and reported strong ensemble performance. These works establish local relevance for machine-learning price estimation. They do not remove the need to test on the particular datasets and target definition used here: source period, listing population, preprocessing and the distinction between asking and transaction prices affect how results can be compared.

Random Forest combines predictions from independently randomized trees (Breiman, 2001), while XGBoost builds trees sequentially to improve the ensemble’s fit (Chen and Guestrin, 2016). These papers provide methodological foundations for two of the project’s candidate models. Linear and Ridge regression provide simpler additive baselines; logarithmic target transformation can reduce the influence of a long right tail in prices, though metrics are calculated after inverse transformation in the project. The models are therefore complementary candidates rather than assumptions that one algorithm must be best.

## 2.2 Temporal evaluation and model selection

Randomly shuffled folds estimate performance when train and validation observations can reasonably be treated as exchangeable. When temporal transfer is relevant, chronological validation better mimics training on earlier observations and evaluating later. Forward-chaining folds progressively expand the training window and predict the next chronological block. The final model selection uses five such folds over Dataset 1 plus the earlier portion of Dataset 2. The latest Dataset 2 dates are reserved for a cross-period evaluation check. Cross-validation guidance is context-dependent; evaluation design should match the prediction question (Bergmeir, Hyndman and Koo, 2018).

## 2.3 Residual and unsupervised anomaly detection

Residual-based review compares an observation with a prediction model’s expected value. Large positive or negative residuals identify listings that differ from that model’s estimate. This strategy is directly linked to the project’s target, asking price, but it inherits prediction bias and shift. A detector can flag many later records when a model systematically underpredicts the later dataset; such a pattern is not proof that every flagged listing is individually anomalous.

LOF is a density-based method that compares the local density around an observation with the density around its neighbours (Breunig et al., 2000). In this implementation, it uses only vehicle age, engine capacity and mileage. It does not use price, so it identifies unusual combinations of profile features rather than unusual asking prices. Since the project has no verified anomaly labels, the LOF output is interpreted as a profile-review signal rather than measured detection performance.

## 2.4 Explainability

SHAP provides additive feature-attribution values for individual model predictions (Lundberg and Lee, 2017). Global mean absolute SHAP values summarize the magnitude of contributions across an explained sample; signed local values show whether a feature moves a prediction up or down relative to the explainer’s reference expectation. These quantities describe the model’s prediction, not causation and not the difference between actual asking price and predicted price. This distinction is material in this project: SHAP can describe how the model formed the estimate for a flagged record, but it does not establish why the seller chose the price or why the residual was large.

## 2.5 Research gap and project position

The proposal positioned the work at the intersection of Sri Lankan price estimation, residual-based review, profile anomaly detection and model explanation. The implemented contribution is narrower than the proposal’s strongest wording: it combines these components in one workflow and evaluates price prediction across two dataset periods, while flagging residuals and unusual profiles. It does not validate anomaly detection against verified labels and does not calculate SHAP explanations of the residual/flag mechanism itself. Its contribution is therefore an evaluated screening prototype and a transparent account of its limitations, rather than a validated fraud detector.

## 2.6 Conceptual framework

The framework prepares and evaluates price models, then produces two separate review signals: relative price-residual flags and LOF vehicle-profile flags. SHAP describes model predictions. Figure 4.1 shows how these stages fit into the implemented workflow.

# Chapter 3 – Requirements and Methodology

## 3.1 Research and development approach

The project uses quantitative model evaluation: compare regressors on held-out data and cross-validation, then review price residuals and unusual vehicle profiles. Python was selected because its libraries support the project’s data tables, preprocessing pipelines, tree models and explanations. Pandas handles tabular data, scikit-learn provides preprocessing, regressors and validation, XGBoost provides boosted trees, and SHAP explains predictions. A notebook and batch scripts suit this offline research workflow; a database or live service was outside the project scope. `run_project.py` runs the workflow; the optional command-line and Streamlit vehicle-check demos show the prototype.

The implemented work followed these stages: data inspection and cleaning, common-table preparation, model comparison and forward-CV selection, anomaly review, SHAP analysis, and prototype/report preparation. Add the approved date-based project plan and weekly-log evidence separately, and explain any differences between the plan and the work completed. The available project records do not establish stakeholder interviews or user acceptance testing.

## 3.2 Functional and non-functional requirements

The following are reconstructed from implemented behaviour and should be reconciled with the approved requirements specification, if one exists.

| ID | Requirement | Evidence / verification | Status |
|---|---|---|---|
| FR1 | Read cleaned vehicle listings and construct a shared model table | `src/data_preparation/prepare_model_data.py`; generated processed table | Implemented |
| FR2 | Join monthly market context by listing month | `src/data_preparation/prepare_market_context.py` and `integrate_market_context.py` | Implemented for available months |
| FR3 | Compare asking-price models using vehicle-only and exchange-rate-aware features | `src/modeling/final_model_evaluation.py`; consolidated evaluation table | Implemented and evaluated |
| FR4 | Produce relative price deviations and low/high review flags | anomaly candidate CSV and thresholds | Implemented; no verified labels |
| FR5 | Identify unusual numeric vehicle profiles independently of price | LOF output fields and summary CSV | Implemented |
| FR6 | Explain global and selected local model predictions | SHAP result CSVs and figure | Implemented; prediction attribution only |
| FR7 | Present saved results for review | static plots and CSV result tables | Implemented; user acceptance evidence to add |
| NFR1 | Avoid train/test leakage during preprocessing | preprocessing is inside estimator pipeline | Supported by implementation |
| NFR2 | Reproduce the project workflow from repository root | `run_project.py`, fixed random seeds and saved output structure | Completed on 13 December 2026; environment/data setup required |
| NFR3 | Make outputs interpretable and traceable | grouped CSV/figure folders, README and this report | Implemented; report needs final evidence links |
| NFR4 | Treat flags as review signals and protect against unsupported claims | project wording and outputs | Implemented as a methodological constraint |

## 3.3 Data sources and preparation

Dataset 1 is a public Sri Lankan vehicle-advertisement dataset covering 6 September 2022 to 2 April 2023 (ivantha, n.d.). The notebook selects Cars and extracts fields from the properties structure while preserving row alignment. It removes 203 incomplete make/model/year records and 14 records without usable prices, plus seven clearly invalid prices. Engine values below 400 cc or above 6,000 cc (357 values) and mileage above 600,000 km (96 values) are set missing; four future manufacturing years are also set missing. Other unusual prices are retained because price outliers are relevant to this study. `Other brand` listings are excluded as a scope decision, which may omit genuine cars. The cleaned dataset has 47,958 rows and 39 columns.

Dataset 2 contains 9,788 listings from 3 December 2024 to 5 February 2025 (prasadnirmal, n.d.). The project preserves `price_original` and creates `price_lkr = price_original × 100,000`. This approved working conversion is based on review of plausible local price magnitudes; the publisher does not independently specify the unit. Dataset 2 metrics are conditional on this assumption. Mileage above 600,000 km is set missing in model-table preparation, with rows retained.

The common table contains 57,746 rows. It derives vehicle age at listing and standardizes category text. Configuration A uses age, engine capacity, mileage, make, model, transmission, fuel type and condition. Configuration B adds monthly USD/LKR average. Import-policy labels and DMT counts are retained as context only. Exchange-rate context is compiled from Central Bank data; transfer counts are excluded from model inputs because December 2024 coverage is missing (Central Bank of Sri Lanka, n.d.; Department of Motor Traffic, 2022, 2023, 2025). Dataset 1 rates range from 321.4 to 363.4, while Dataset 2 rates range from 291.7 to 296.8; the combined modelling table spans 291.7–363.4. The saved monthly exchange-rate series currently extends to September 2026, while the vehicle listings end in February 2025; the additional rate months let the demo construct an input but do not provide later vehicle examples or validate such predictions. The cleaned Dataset 1 price range is LKR 38,500–249 million, with a median of LKR 5.1 million. Under the adopted conversion, Dataset 2 ranges from LKR 265,000 to 79 million, with a median of LKR 4.3 million.

The project did not implement make/model-specific manufacturing-year range validation. A suspicious record such as a Toyota Aqua manufactured in 1996 may therefore remain. This is a data-quality limitation requiring review against source evidence; it is not silently corrected in this analysis.

## 3.4 Exploratory data analysis

The notebook checks data types, missing values and duplicates, then plots numerical and categorical distributions, Spearman correlations, and price relationships with year, engine size and mileage. Prices are shown on a logarithmic axis because their distributions are strongly right-skewed. The distributions are examined separately for each dataset; they are not treated as one continuous market series. EDA supports cleaning and feature understanding but does not establish causation. Scaling and one-hot encoding are applied in the model pipelines, not to the notebook data generally.

![Dataset 1 exploratory distributions](eda_dataset1_distributions.png)

*Figure 3.1. Dataset 1 manufacturing year, engine capacity, mileage and asking-price distributions. Price uses a logarithmic horizontal axis.*

![Dataset 2 exploratory distributions](eda_dataset2_distributions.png)

*Figure 3.2. Dataset 2 distributions under the project’s working price conversion. Price values are conditional on the conversion assumption.*

## 3.5 Preprocessing and leakage control

Numeric missing values are imputed with the training-fold median; categorical values are imputed with the most frequent training category and one-hot encoded. Unknown categories at evaluation time are ignored by the encoder. Standard scaling is enabled for linear and regularised linear models; tree models use unscaled numeric values. The preprocessing transformer and estimator are fitted together in a pipeline, so imputation values, category levels and scaling parameters are learned from that fold’s training data only. This avoids using validation or test distributions to fit preprocessing.

## 3.6 Model design

The feature-free median baseline predicts the training-target median without vehicle features. The candidate comparison covers Linear Regression, Ridge Regression and their log-target variants; Random Forest with one-hot and combined make-model target encoding; XGBoost with one-hot and combined make-model target encoding; and CatBoost with separate make/model or combined make-model handling. Random Forest and XGBoost one-hot encode their standard categorical features; target encoding applies to the combined make-model field in the relevant variants. CatBoost handles categorical features natively. Vehicle-only and vehicle-plus-USD/LKR configurations are compared where implemented. Log-target models apply `log1p` during fitting and `expm1` to return predictions to LKR. The selected Random Forest uses combined make-model target encoding within the training pipeline; it is one global estimator, not a separate estimator for each pair. A separate tuning experiment compared Random Forest minimum leaf sizes, XGBoost tree depths and CatBoost depths using five-fold forward-chaining CV; the latest Dataset 2 evaluation was not used to tune. Detailed fold and setting results are retained in `hyperparameter_tuning_results.csv`.

## 3.7 Evaluation design

The time split uses the first 80% of Dataset 1's distinct listing dates for training and its final 20% for chronological validation; same-day listings stay together. For later-period evaluation, the earlier 80% of Dataset 2's distinct dates is combined with Dataset 1 for development and the latest 20% of dates is evaluated. Five expanding-window forward-chaining folds on the development pool support model comparison. The demo model was selected after reviewing all evaluation variants, prioritising MAE on the latest Dataset 2 period to match the intended later-period use case. Since this period informed selection, it is selection evidence rather than an untouched final test. MAE, RMSE and R-squared are reported:

```text
MAE  = (1/n) Σ |yᵢ − ŷᵢ|
RMSE = √[(1/n) Σ (yᵢ − ŷᵢ)²]
R²   = 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)²
```

Here, `yᵢ` is the observed asking price, `ŷᵢ` the predicted price and `ȳ` the mean observed price in that evaluation set. MAE is average absolute error in LKR; RMSE penalises large errors more; R² compares the model with predicting the evaluation mean and can be negative.

## 3.8 Anomaly and explanation methods

For price flags, the relative deviation is `(actual_lkr − predicted_lkr) / predicted_lkr`. Predictions are floored at LKR 1 before calculating the ratio. The lower and upper limits are the 2.5th and 97.5th percentiles of earlier out-of-fold deviations:

```text
rᵢ = (yᵢ − ŷᵢ) / ŷᵢ
low flag  if rᵢ < Q₂.₅%(r);   high flag if rᵢ > Q₉₇.₅%(r)
```

For Dataset 1 validation, the selected model's cutoff pair is calculated from pre-validation development-period OOF deviations. For the latest Dataset 2 evaluation, the pair uses all development-period OOF deviations. The demo uses a third pair calculated from full-history forward-chaining OOF deviations. These separate selected-model cutoffs use the 2.5th and 97.5th percentiles; evaluation listings do not set their own limits. They are empirical review rules, not a labelled optimum or a guarantee of correct detection.

LOF uses imputed and standardized vehicle age, engine capacity and mileage, with 35 neighbours and contamination set to 0.05; price is excluded. SHAP TreeExplainer explains the selected Random Forest using a 20-row development-data background sample and a sample of 50 later-period listings, plus an illustrative Toyota Aqua and a low-price-flag listing. For a listing, the SHAP decomposition is:

```text
model prediction = reference prediction + Σ feature contributions
```

Global values are mean absolute contributions; local signed values show how features move a prediction relative to the reference. They are not discounts/additions to the asking price and do not explain the actual-minus-predicted residual directly.

# Chapter 4 – System Design and Implementation

## 4.1 Architecture

The workflow is implemented as Python modules around the cleaned notebook outputs. The notebook creates cleaned datasets and EDA evidence. Preparation scripts create the common vehicle table and monthly context table. A shared model module defines candidate pipelines and chronological folds; one evaluator produces a consolidated comparison and saves the selected model artifacts. Diagnostic modules calculate permutation importance/VIF, residual and LOF flags, SHAP summaries and figures. `run_project.py` runs the reproducible batch workflow in order. `vehicle_check_app.py` and `sample_vehicle_check.py` run the same selected-model vehicle check through a UI or terminal; saved research results are presented through the report figures and tables.

![Project architecture overview](project_architecture_overview.png)

*Figure 4.1. Implemented workflow and distinct price-residual and LOF profile signals. Dataset 2 is evaluated separately from Dataset 1.*

## 4.2 Implementation components

| Stage | Main role | Evidence location |
|---|---|---|
| Cleaning and EDA | Inspect and clean each source; describe distributions and relationships | Notebook and executed copy under `outputs/notebooks/` |
| Data preparation | Build a common vehicle table and join available monthly context | Processed tables under `data/processed/` |
| Model comparison and selection | Compare model families/configurations across time splits and forward CV; select the demo estimator after reviewing trade-offs, prioritising latest-period MAE | `outputs/results/model_evaluation/model_evaluation_results.csv` |
| Diagnostics | Calculate VIF, permutation importance, price residuals, LOF flags and SHAP | Grouped CSVs under `outputs/results/` |
| Presentation | Present static figures and selected result tables | `outputs/figures/`; `outputs/results/` |

## 4.3 Feature diagnostics

VIF and permutation importance were used as post-fit diagnostics, not as automatic feature-selection rules. Their results are reported in Chapter 6.

## 4.4 Prototype and user interaction

The optional CLI and Streamlit vehicle-check demo request listing month, vehicle year, engine capacity, mileage, make, model, transmission, fuel type, condition and asking price. Both use the same shared service and selected Random Forest model fitted on the combined modelling table. They show the estimate, residual-cutoff review flag, LOF profile signal, exchange-rate context and local SHAP contributions. When a selected month has no vehicle listings in the training data, the demo displays a data-coverage note; the monthly exchange-rate context may still be available. The monthly rate series currently extends to September 2026, but vehicle listings end in February 2025, so a later rate does not provide later-period vehicle training or evaluation. This is a research demonstration, not a deployed service.

# Chapter 5 – Testing and Verification

## 5.1 Verification performed

The batch workflow completed on 13 December 2026 and regenerated the processed tables, model results, diagnostics and figures. It requires both raw CSVs in `data/raw/` and the packages in `requirements.txt`. The command-line sample check has also been run with example listings. The final submission should include the saved run log, environment details and selected screenshots as evidence.

## 5.2 Required test-case evidence

The coursework brief expects testing evidence. The workflow and sample-check runs are recorded above. The implementation checks below were reviewed against the code and outputs; include the relevant excerpts or recorded assertions in the submitted evidence.

| Test | Expected result | Evidence / status |
|---|---|---|
| Full workflow with both raw datasets | Pipeline completes and expected outputs are written | Completed 13 December 2026; attach run log |
| Chronological split and preprocessing | Validation follows training; preprocessing is fitted within each training pipeline | Confirmed in implementation; attach code evidence |
| Residual threshold calibration | Evaluation rows do not set their own cutoffs | Threshold CSV and implementation reviewed |
| LOF input independence | LOF uses age, engine and mileage, not price | Confirmed in implementation |
| Sample listing check | Valid inputs produce estimate and review signals | Example run completed; attach its input/output record |

## 5.3 Model evaluation measures

The feature-free median baseline predicts the training-set median for every listing. It provides a reference for judging whether vehicle inputs improve predictions.

# Chapter 6 – Results

## 6.1 Dataset and split summary

After cleaning, Dataset 1 contains 47,958 listings, Dataset 2 contains 9,788, and the common table contains 57,746 rows. Dataset 1’s final fifth by distinct listing dates is the chronological validation set (9,048 rows), with 38,910 training rows. Dataset 2 is split by distinct dates: its earlier 5,706 rows are added to Dataset 1 for development and its latest 4,082 rows (24 January–5 February 2025) are the later-period evaluation. The periods are separated and use different data sources, so differences may reflect both time and source composition.

Because several candidates use a combined make-model feature, pair coverage was checked for the principal chronological splits. A pair is counted as seen when the exact normalized make-model combination appears in that split's training data. This describes evaluation coverage; it does not mean the model uses a separate estimator for each pair.

| Evaluation split | Distinct pairs in training | Distinct pairs in evaluation | Evaluation pairs seen in training | Evaluation listings with a seen pair |
|---|---:|---:|---:|---:|
| Dataset 1 chronological validation | 611 | 475 | 459 | 9,028 / 9,048 (99.8%) |
| Dataset 1 training; full Dataset 2 test | 627 | 1,572 | 214 | 5,048 / 9,788 (51.6%) |
| Dataset 1 + early Dataset 2 training; latest Dataset 2 dates | 1,518 | 988 | 521 | 3,543 / 4,082 (86.8%) |

The latest-period evaluation has substantially more seen-pair coverage after early Dataset 2 listings are added to training. In the separate Dataset 1-only to full-Dataset-2 comparison, almost half of the evaluation listings have make-model pairs absent from training. Across the five forward-chaining folds, the share of evaluation listings with a seen pair ranges from 80.5% to 99.6%, as training history grows. “Seen” means at least one training listing for that pair; it does not guarantee enough examples for a reliable pair-specific estimate. Exact pair and listing counts for every fold and the 30-row support comparison are in `outputs/results/model_evaluation/make_model_split_coverage.csv`.

## 6.2 Predictive performance

Table 6.1 summarises selected rows from the consolidated `model_evaluation_results.csv`. Values are rounded to three decimal millions of LKR. It shows the selected model alongside the key competing result for each evaluation purpose; the CSV retains every candidate, fold and training strategy.

| Evaluation | Model and configuration | MAE (LKR m) | RMSE (LKR m) | R-squared |
|---|---|---:|---:|---:|
| Dataset 1 chronological validation | Selected RF, vehicle + USD/LKR | 0.983 | 3.591 | 0.885 |
| Dataset 1 chronological validation | XGBoost make-model target encoding, vehicle-only | 0.957 | 3.535 | 0.888 |
| Combined forward CV, five-fold mean | XGBoost depth 8, vehicle + USD/LKR | 1.077 | 3.291 | 0.852 |
| Combined forward CV, five-fold mean | Selected RF, vehicle + USD/LKR | 1.158 | 3.432 | 0.831 |
| Dataset 1 training; full Dataset 2 test | Random Forest, vehicle + USD/LKR | 1.582 | 2.961 | 0.539 |
| Dataset 2 latest 20% of dates | Selected RF, vehicle + USD/LKR | 0.698 | 1.600 | 0.870 |
| Dataset 2 latest 20% of dates | XGBoost depth 8, vehicle + USD/LKR | 0.800 | 1.524 | 0.882 |
| Dataset 2 latest 20% of dates | Feature-free median baseline | 2.904 | 4.448 | -0.008 |

The selected RF is not the winner on every split or metric. XGBoost with USD/LKR has the best mean forward-CV MAE and the best latest-period RMSE/R-squared, while the selected RF has the lowest MAE on the latest-period evaluation. The selection reflects the project's emphasis on typical absolute price error for later-period estimates when earlier Dataset 2 listings are available. Because these latest-period scores informed selection, they must not be described as an independent final test. The separate Dataset 1-training-to-full-Dataset-2 comparison is also useful context, but it represents a different training pool and question. All Dataset 2 comparisons are conditional on the adopted price conversion; a later, independently collected dataset is needed for stronger confirmation.

![Model performance comparison](../outputs/figures/model_metrics_comparison.png)

*Figure 6.1. MAE, RMSE and R-squared across Dataset 1 validation, combined forward-chaining CV, the Dataset 1-to-full-Dataset-2 comparison and the latest-20%-of-Dataset-2 evaluation. Highlighting identifies each metric winner.*

![All-model Dataset 2 actual versus predicted prices](../outputs/figures/all_models_dataset2_actual_vs_predicted.png)

*Figure 6.2. Actual versus predicted prices for all ten model variants on the same 4,082 latest-period Dataset 2 listings, using vehicle features plus USD/LKR. All panels use a 0–30 million LKR display range for readability; values outside the range are clipped, but remain included in the evaluation metrics. The dashed diagonal indicates a perfect estimate; the selected Random Forest is included.*

![Period feature comparison](../outputs/figures/dataset_period_distribution_comparison.png)

*Figure 6.3. Mean numeric feature levels across Dataset 1 training/validation and Dataset 2 early/latest periods. The lines compare four evaluation subsets; Dataset 1 and Dataset 2 are separate source periods, not a continuous trend.*

## 6.3 Anomaly review results

The selected Random Forest uses model-specific 2.5th and 97.5th percentile cutoffs calculated from OOF relative deviations. For Dataset 1 validation the limits are -0.554 and +0.408; for the latest Dataset 2 evaluation they are -0.547 and +0.451. These are evaluation-specific threshold rows in `residual_thresholds.csv`. The demo loads a separate full-history OOF pair (-0.548 and +0.484), so its calibration matches the history used to fit the demo model more closely. The cutoffs are global across make/model groups and should be interpreted as review triggers relative to the model's overall error distribution.

On the 4,082 latest-period Dataset 2 listings, the selected model flags 72 low and 118 high asking prices; LOF flags 360 unusual vehicle profiles. On Dataset 1 chronological validation, it flags 162 low and 185 high prices; LOF flags 477 unusual profiles. These are candidate review signals. Since no verified anomaly labels exist, these counts do not measure detector accuracy; no precision, recall or F1 score is claimed.
![Anomaly review summary](../outputs/figures/anomaly_detection_comparison.png)

*Figure 6.4. Counts of price-residual and LOF profile review signals; counts do not measure detection correctness.*

## 6.4 Feature diagnostics

VIF, Pearson correlations and permutation importance were used as diagnostics, not as automatic feature-selection rules. The correlation matrix and VIF were calculated for the four numeric inputs—vehicle age, engine capacity, mileage and USD/LKR—using the 53,664-row development training pool (Dataset 1 plus early Dataset 2); the latest Dataset 2 test period was excluded. Vehicle age and mileage had the largest pairwise correlation (0.63), while the maximum VIF was 1.87. These values do not indicate strong multicollinearity in the numeric inputs. The permutation-importance panel is measured separately on the latest Dataset 2 test listings and shows how shuffling each feature changes MAE.

![Feature diagnostics](../outputs/figures/selected_model_feature_diagnostics.png)

*Figure 6.5. Selected-model permutation importance on the latest Dataset 2 test and VIF diagnostics for numeric features in the development training pool. Importance indicates model reliance, not causal influence.*

![Numeric-feature correlation heatmap](../outputs/figures/numeric_feature_correlation_heatmap.png)

*Figure 6.6. Pearson correlations among numeric features in the development training pool. Vehicle age and mileage have the strongest pairwise correlation (0.63); the other pairwise values are smaller in magnitude.*

## 6.5 SHAP results

For the selected Random Forest, the 50-listing global SHAP sample had the largest mean absolute contributions for combined make-model (about LKR 1.58m), vehicle age (LKR 1.46m), USD/LKR (LKR 0.86m) and transmission (LKR 0.73m). These values summarize contribution magnitudes for that sample; they are not causal price changes or effects on the asking price.

The local example uses a specific Toyota Aqua listing dated 2 February 2025 (2012 model year; asking price LKR 7.095m; model estimate about LKR 7.093m), selected because it was within the price cutoffs. Its SHAP reference prediction is about LKR 7.407m, based on the 20-row background sample; signed feature contributions bridge the reference to the model estimate. SHAP explains the estimate, not why a seller chose the asking price or why a price flag was raised.

![SHAP results](../outputs/figures/shap_model_explanations.png)

*Figure 6.7. Global contribution magnitudes and local explanations from the selected Random Forest. SHAP explains the estimate, not anomaly status or seller intent.*

# Chapter 7 – Discussion

## 7.1 RQ1: expected asking-price estimation

Feature-based models generally improved on the feature-free median baseline. The selected model is Random Forest with combined make-model target encoding and USD/LKR, chosen after reviewing all variants and splits and prioritising latest-period MAE. This is a practical choice for the stated use case, not a claim of universal superiority: XGBoost leads forward-CV MAE and latest-period RMSE/R-squared, while the selected RF leads latest-period MAE. Because the latest-period scores informed selection, they are not an independent final test.

USD/LKR is the only market-context model input. Its permutation importance is interpreted for the relevant evaluation set and is not evidence of a causal price effect. Import-policy labels and DMT counts remain context-only and are excluded from model inputs.

## 7.2 RQ2: price residuals and profile anomaly signals

Residual flags identify listings with relative deviations outside their evaluation-specific OOF percentile limits. LOF identifies unusual age/engine/mileage profiles. The signals can overlap, but overlap does not establish correctness because neither is checked against verified labels. They offer complementary triage views: price relative to estimate versus rarity in vehicle-feature space.

The Dataset 2 high-price flags warrant review. Calibration does not eliminate possible shifts in model errors between sources or periods. A manually reviewed, stratified sample of flagged and unflagged records using domain criteria would be needed to test whether the flags correspond to questionable listings. The current results cannot establish false-positive rates.

## 7.3 RQ3: contributing features and temporal behaviour

Age, engine capacity and make/model were prominent in permutation and SHAP diagnostics. These are model associations, not causal effects. SHAP results are tied to a fitted model, a background dataset and the sampled listings. Although the project can show prediction factors for selected flagged records, the current SHAP output does not explain the residual calculation or flag threshold. Thus the proposal’s stronger goal of explaining why an individual listing was flagged is only partially achieved.

The difference between Dataset 1 and Dataset 2 evaluation results suggests limited transferability from the earlier data. It is not possible to attribute the difference solely to market change because collection source, category representation, period and Dataset 2 price conversion may also matter. No causal inference is claimed. Evaluation on a third harmonized dataset and human-reviewed labels would strengthen this conclusion.

## 7.4 Methodological reflection

The project retains unusual prices except for clearly invalid records, because extreme prices are relevant to the research. It also keeps preprocessing inside each training pipeline and evaluates Dataset 2 separately. However, without verified labels, the workflow cannot measure anomaly-detector accuracy. Some implausible make/model-year combinations may also remain because identity-specific year checks were not implemented.

# Chapter 8 – Conclusion and Recommendations

## 8.1 Conclusion

This project implemented a reproducible pipeline to estimate used-car asking prices, generate relative price-deviation review flags, detect unusual vehicle profiles with LOF and explain model estimates with SHAP. After reviewing all evaluation variants, the project selected Random Forest with combined make-model target encoding and USD/LKR for the demo, prioritising MAE on the latest Dataset 2 period. XGBoost depth 8 with USD/LKR leads forward-CV MAE and latest-period RMSE/R-squared, while the selected RF leads latest-period MAE. The latest-period results informed selection, so independent later-period evaluation is still needed.

The system is a research screening prototype. Dataset 2 outcomes depend on an undocumented source-unit conversion; the datasets cover short, separate periods; anomaly labels are unavailable; and SHAP explains estimates rather than price deviations. Flags are candidates for review, not judgements that a listing is false, fraudulent or unfair.

The project completed data preparation, model comparison, two complementary review signals, SHAP prediction explanations and later-period evaluation. The main unresolved research needs are verified anomaly review labels and independent evaluation on new, harmonised data.

## 8.2 Limitations

1. Dataset 2 publisher does not independently document the unit behind `price_original`; metrics depend on the adopted factor of 100,000.
2. The two datasets are separated in time and differ by source; this prevents continuous trend and causal interpretation.
3. Asking prices are not confirmed sale prices and may include negotiation margins or inaccurate entries.
4. There are no verified anomaly labels or systematic manual-review outcomes; detection performance cannot be measured.
5. Dataset 2 high-price flag counts may reflect domain shift and systematic underprediction.
6. The available data cover short, separate periods; estimates beyond their dates require new evaluation. Import-policy labels are excluded from model inputs because a consistent, reusable policy feature was not established.
7. Make/model-specific year-range validation is not implemented; some logically suspicious records may remain.
8. Market-context data are manually compiled, with incomplete DMT counts, and context importance is split-dependent.
9. SHAP uses a sampled background and selected records, explains model prediction only, and is not a causal explanation.
10. Excluding `Other brand` listings and having 4,146 missing body-type values may affect population coverage; body type is not used as a common model feature.
11. The prototype is not a live marketplace service and its estimates are not validated for real purchasing decisions.

## 8.3 Future work

1. Obtain source documentation or publisher confirmation for Dataset 2 price units and, if possible, verify a stratified sample against original listings.
2. Establish a domain-reviewed label protocol for a sample of flagged and unflagged listings; measure inter-reviewer agreement and then evaluate precision/recall where labels support it.
3. Add conservative make/model-year plausibility checks for sufficiently represented groups, using source evidence and review queues rather than automatic deletion of uncertain records.
4. Collect harmonized listings over continuous time and evaluate rolling temporal transfer with recurring retraining; add market features only where complete and supported by training data.
5. Develop an explanation of the residual/flag itself, separate from SHAP price decomposition, and evaluate whether users can interpret both correctly.
6. Improve rare/unseen make-model handling and uncertainty communication before any operational use.

## 8.4 Learning outcomes and LEPSI reflection

The project’s main professional and ethical risk is that a statistical flag could be mistaken for proof of fraud or an objective price judgement. The prototype therefore presents flags as review candidates and reports the assumptions behind the model. Legally, the final submission should confirm the dataset licences and source terms; the project uses prepared public datasets and does not scrape live listings. Socially, inaccurate estimates could mislead a buyer or unfairly affect a seller if used without review. The project is not suitable for automated decisions about listings. Add the student’s own reflection on the required learning outcomes, relevant modules and skills gained, and confirm the approved SPER/ethics position from project records.

# References

Basnayaka, D. (2023) *Prediction of Market Price for Used Cars in Sri Lanka Based on Machine Learning Approaches*. MSc dissertation, Informatics Institute of Technology. Available at: [PDF](https://dlib.iit.ac.lk/xmlui/bitstream/handle/123456789/1634/20200363.pdf?sequence=1&isAllowed=y) (Accessed: 13 December 2026).

Bergmeir, C., Hyndman, R.J. and Koo, B. (2018) ‘A note on the validity of cross-validation for evaluating autoregressive time series prediction’, *Computational Statistics & Data Analysis*, 120, pp. 70–83. Available at: [author-hosted PDF](https://robjhyndman.com/papers/cv-wp.pdf) (Accessed: 13 December 2026).

Breiman, L. (2001) ‘Random forests’, *Machine Learning*, 45, pp. 5–32. Available at: [full-text PDF](https://m.mri-q.com/uploads/3/4/5/7/34572113/breiman2001_article_randomforests.pdf) (Accessed: 13 December 2026).

Breunig, M.M., Kriegel, H.-P., Ng, R.T. and Sander, J. (2000) ‘LOF: identifying density-based local outliers’, in *Proceedings of the 2000 ACM SIGMOD International Conference on Management of Data*. New York: ACM, pp. 93–104. Available at: [full-text PDF](https://cs.fit.edu/~pkc/ml/related/breunig00sigmod.pdf) (Accessed: 13 December 2026).

Central Bank of Sri Lanka (n.d.) *Exchange rates: monthly average exchange rates*. Available at: [exchange-rate page](https://www.cbsl.gov.lk/en/rates-and-indicators/exchange-rates) and [monthly average exchange-rate data](https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/sheets/IF_Monthly_Average_Exchange_Rates_September%202026.xlsx) (Accessed: 13 December 2026).

Chen, T. and Guestrin, C. (2016) ‘XGBoost: a scalable tree boosting system’, in *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*. New York: ACM, pp. 785–794. Available at: [full-text PDF on arXiv](https://arxiv.org/pdf/1603.02754) (Accessed: 13 December 2026).

Department of Motor Traffic (2022) *Monthly transfer of vehicles 2022*. Available at: [PDF](https://dmt.gov.lk/images/2023/transfer/Monthly_Transfer_of_Vehicles_2022.pdf) (Accessed: 13 December 2026).

Department of Motor Traffic (2023) *Monthly transfer of vehicles 2023*. Available at: [PDF](https://dmt.gov.lk/images/2023/transfer/Monthly_Transfer_of_Vehicles_2023.pdf) (Accessed: 13 December 2026).

Department of Motor Traffic (2025) *Monthly transfer of vehicles 2025*. Available at: [PDF](https://dmt.gov.lk/images/2026/Monthly_Transfer_of_Vehicles_2025.pdf) (Accessed: 13 December 2026).

Government of Sri Lanka (2024–2026) *Vehicle import and duty gazettes*. Available at: [Gazette 2415-35](https://documents.gov.lk/view/extra-gazettes/2024/12/2415-35_E.pdf), [Gazette 2421-04](https://documents.gov.lk/view/extra-gazettes/2025/1/2421-04_E.pdf), [Gazette 2421-44](https://documents.gov.lk/view/extra-gazettes/2025/1/2421-44_E.pdf), [Gazette 2488-56](https://documents.gov.lk/view/egz/2026/5/2488-56_E.pdf) and [Treasury acts and gazettes](https://www.treasury.gov.lk/acts-gazettes-circulars) (Accessed: 13 December 2026).

ivantha (n.d.) *Sri Lanka Vehicle Ads dataset*. Kaggle. Available at: [dataset page](https://www.kaggle.com/datasets/ivantha/sri-lanka-vehicle-ads-dataset) (Accessed: 13 December 2026).

Jayadeera, T.P. and Jayamanne, D.J. (2019) ‘Fair price prediction system for used cars in Sri Lanka using machine learning and robotic process automation’, in *International Conference on Business Innovation (ICOBI)*. Sri Lanka: NSBM Green University, pp. 248–253. Available at: [paper PDF](https://dspaceapi.nsbm.ac.lk/server/api/core/bitstreams/ad91040b-31d2-4859-b8a7-51f2def56c7d/content) (Accessed: 13 December 2026).


Lundberg, S.M. and Lee, S.-I. (2017) ‘A unified approach to interpreting model predictions’, in *Advances in Neural Information Processing Systems 30*, pp. 4765–4774. Available at: [full-text PDF](https://proceedings.neurips.cc/paper_files/paper/2017/file/8a20a8621978632d76c43dfd28b67767-Paper.pdf) (Accessed: 13 December 2026).

prasadnirmal (n.d.) *Sri Lankan Second Vehicle/Car Price dataset*. Kaggle. Available at: [dataset page](https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset) (Accessed: 13 December 2026).

# Appendices

## Appendix A – Reproducibility and installation guide

The workflow is run from the repository root with `python run_project.py`. It requires `vehicles.csv` and `car_price_dataset.csv` in `data/raw/` and dependencies from `requirements.txt`. It executes the cleaning/EDA notebook to a separate output copy and then runs preparation, consolidated model evaluation, diagnostics, anomaly analysis, SHAP and plotting. The CLI sample check is run with `python -m src.apps.sample_vehicle_check`; the Streamlit vehicle UI is launched with `python -m streamlit run src/apps/vehicle_check_app.py`. Raw source data are not committed to the repository.

## Appendix B – Output evidence index

| Evidence | Location | Use in report |
|---|---|---|
| Consolidated model evaluation | `outputs/results/model_evaluation/model_evaluation_results.csv` | Candidate, configuration, split/fold and metric results |
| Make-model split coverage | `outputs/results/model_evaluation/make_model_split_coverage.csv` | Distinct pair counts and seen/unseen evaluation coverage |
| Period feature summary | `outputs/results/data_diagnostics/period_feature_summary.csv` | Mean values and row counts used to draw Figure 6.3 |
| All-model latest-period predictions | `outputs/results/model_evaluation/dataset2_latest20_all_model_predictions.csv` | Matched listing-level predictions for the ten-model comparison figure |
| Hyperparameter tuning results | `outputs/results/model_evaluation/hyperparameter_tuning_results.csv` | Forward-CV scores for tested tree settings |
| Selected-model predictions | `outputs/results/model_evaluation/selected_model_evaluation_predictions.csv` | OOF/evaluation estimates used in residual analysis |
| Anomaly counts and overlap | `outputs/results/anomaly_detection/anomaly_detection_summary.csv` | Residual and LOF summary |
| Calibrated thresholds | `outputs/results/anomaly_detection/residual_thresholds.csv` | Cutoff explanation |
| Listing-level flags | `outputs/results/anomaly_detection/price_anomaly_candidates.csv` | Example candidate review |
| Permutation importance and VIF | `outputs/results/feature_diagnostics/` | Feature diagnostics |
| Global/local SHAP tables | `outputs/results/shap/` | Prediction explanations |
| Static figures | `outputs/figures/` | Figures 6.1-6.7 |
| Tuning figure | `outputs/figures/hyperparameter_tuning_comparison.png` | Comparison of tested tree settings using forward-CV MAE and fold variation |

## Appendix C – Student evidence still to add

1. Current RGU/IIT title page, declaration and AI-use statement.
2. Approved project plan/Gantt chart, risk register and weekly project log.
3. Final requirements specification and traceability from requirements to test cases.
4. Executed functional and non-functional test records, including actual outcomes.
5. Screenshots of notebook EDA, vehicle-check prototype, CLI sample check and representative outputs if required.
6. Installation/user guide screenshots and viva demonstration plan.
7. Personal learning-outcome and LEPSI reflection.
8. Exact dataset and government-source references, citations and access dates.
9. Final automatic table of contents, lists of figures/tables, page numbering and word count.

