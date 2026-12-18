# An Explainable Machine Learning Framework for Detecting Abnormal Used-Car Asking Prices in Sri Lanka

**MSc Project Report – Working Draft**  
**Student:**  
**IIT Registration ID:**  
**RGU Registration ID:**  
**Supervisor:**  
**Award:**  
**Institution:**  
**Submission date:**  

> **Draft status:** This is an editable first report draft based on the current code, saved outputs, project proposal and coursework guidance. The author must verify every statement, add personal project-management and testing evidence, and revise the wording in their own voice. Follow the current coursework brief for acknowledgement and disclosure of generative-AI assistance. Do not submit this draft unchanged.

## Declaration

**[AUTHOR INPUT: insert the declaration wording required by the current RGU/IIT submission template and confirm whether a signed declaration page is required.]**

## Abstract

This project developed a machine-learning workflow to estimate Sri Lankan used-car asking prices and flag listings whose prices differ substantially from model estimates. It also uses Local Outlier Factor (LOF) to flag unusual combinations of vehicle age, engine capacity and mileage, and SHAP to explain model predictions. These are review signals, not evidence of fraud or incorrect pricing.

The project combines two separate public datasets: 47,958 cleaned listings from the earlier period and 9,788 listings from the later period. Dataset 2 uses the working conversion `price_lkr = price_original × 100,000`; the publisher does not document this unit, so its results are conditional on that assumption. Models were assessed using Dataset 1 chronological validation, five-fold combined-period forward-chaining CV, and the latest 4,082 Dataset 2 listings as a later-period evaluation.

After reviewing model results across evaluation setups, the demo uses Random Forest with combined make-model target encoding and USD/LKR. Selection prioritised MAE on the latest Dataset 2 period: MAE LKR 0.698 million, RMSE LKR 1.600 million and R-squared 0.870. XGBoost depth 8 with USD/LKR had the lowest forward-CV MAE (LKR 1.077 million) and best latest-period RMSE/R-squared (LKR 1.524 million; 0.882), so no candidate won every measure. With the updated make-model-aware review checks, the selected model produced 80 low-price and 129 high-price flags on the latest-period Dataset 2 evaluation; LOF identified 286 unusual vehicle profiles. These remain review signals, not verified anomaly detections. The latest-period results informed model selection and are not an independent final test.

**Keywords:** used-car prices; Sri Lanka; regression; anomaly detection; Local Outlier Factor; SHAP; temporal validation

## Acknowledgements

**[AUTHOR INPUT: add acknowledgements in your own words, if required.]**

## Contents

**[AUTHOR ACTION: update the automatic table of contents in Word after editing.]**

## List of figures and tables

**[AUTHOR ACTION: generate the list of figures and tables in Word after finalising captions.]**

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

**RQ1.** How accurately can machine-learning models estimate expected used-car asking prices in Sri Lanka from vehicle characteristics and available listing-month exchange-rate context?  
**RQ2.** What price-deviation and vehicle-profile review signals are produced by the residual-cutoff and LOF methods, and what can be concluded about them without verified anomaly labels?  
**RQ3.** Which features contribute most to the selected model’s price estimates, and how do prediction errors and review-signal counts vary across the available evaluation periods?

RQ2 is answered descriptively: the report presents calibrated review limits and flag counts, but cannot establish detection accuracy. RQ3 distinguishes SHAP explanations of estimates from residual flags and compares errors across the available splits without attributing changes solely to market movement.

## 1.5 Scope and delimitations

The study covers cleaned passenger-car advertisements in two available datasets. Common vehicle inputs are vehicle age, engine capacity, mileage, make, model, transmission, fuel type and condition. A separate market-aware configuration adds listing-month USD/LKR average. Import-policy labels and DMT transfer counts remain context-only fields: policy categories were not used as model inputs because a consistent, maintainable assignment for future listing months was not established, and transfer counts have incomplete coverage. The final model comparison therefore does not claim that a controlled policy-feature experiment proved no accuracy benefit. Body type is unavailable as a common field. Location and equipment were not included.

Dataset 1 spans September 2022 to April 2023; Dataset 2 spans December 2024 to February 2025. Their gap and differing source collection mean they are treated as separate periods, not a continuous monthly series. Dataset 2’s target prices depend on the approved conversion assumption and should not be presented as independently verified currency values.

## 1.6 Contributions

The project delivers a reproducible workflow that connects price estimates, residual flags, LOF profile flags, SHAP explanations and saved evaluation results. It also documents the limits of using asking prices from separate datasets without verified anomaly labels.

# Chapter 2 – Literature Review

## 2.1 Used-vehicle price estimation

Sri Lankan studies establish that data-driven vehicle-price estimation and a user-facing fair-price system have already been explored. Jayadeera and Jayamanne (2019) describe a system combining supervised price prediction with robotic process automation, using an online Toyota Corolla dataset and a smaller set of local Toyota Corolla advertisements. Their results chart reports model “scores” for online and Sri Lankan data, with rankings that change between datasets. The paper’s chart does not define the score sufficiently for a reliable comparison with this project’s MAE, RMSE or R-squared; the result is useful as evidence that source population can affect model ranking, not as a directly comparable benchmark.

Basnayaka (2023) reports testing multiple regressors, including Random Forest, Extra Trees, Gradient Boosting, LightGBM and XGBoost, and an averaging ensemble on Sri Lankan vehicle data. The abstract calls its result “91% test accuracy” without defining the measure or giving enough split detail to reproduce it. This project therefore does not compare that percentage numerically with its LKR error metrics.

Several international studies provide useful methodological comparisons. Ishak, Othman and Ahmad (2024) compare linear regression, neural networks, boosted decision trees and decision forests on a public online dataset of worldwide used-car listings: the paper describes 7,253 source rows, then a 5,950-row processed sample for its randomized 70/30 model split. Their untuned boosted decision tree reports R-squared 0.822809, rising to 0.874548 with the reported random-sweep tuning. The paper also compares a neural network and decision forest; these results illustrate that tuning and evaluation protocol matter alongside algorithm choice. Fayyaz, Ali and Khairunnesa (2025) compare ten model variants on a U.S. vehicle dataset using an 80/20 split and five-fold validation; their engineered-feature experiments report R-squared 0.8899 for stacking and 0.8890 for CatBoost, and use SHAP to interpret leading models. These studies support comparing diverse model families and treating feature engineering and validation design as part of the result. Their countries, data sources, price targets, feature sets and evaluation protocols differ from this project, so their numerical scores are not directly rankable against Sri Lankan LKR errors.

The project uses linear and Ridge regression as interpretable additive references, Random Forest as a bagged tree ensemble (Breiman, 2001), XGBoost as a regularised gradient-boosted tree method (Chen and Guestrin, 2016), and CatBoost as another boosting candidate. Log-target variants test whether modelling log price better handles a right-skewed target; their errors are evaluated after predictions are transformed back to LKR. The comparison is empirical: no algorithm is assumed to be best in advance.

## 2.2 Temporal evaluation and model selection

Evaluation design must match the intended prediction task. Shuffled folds can be useful when observations are exchangeable, but they do not directly represent deployment on later listings when price patterns or source composition change over time. Bergmeir, Hyndman and Koo (2018) show that ordinary K-fold cross-validation can be valid for some autoregressive settings under specific error assumptions; this is not a general reason to ignore time order. This project therefore uses chronological validation and forward-chaining folds for its later-listing question. In each forward iteration, the model is fitted on earlier dates and predicts the next block, producing out-of-fold predictions for calibration and model comparison. Model selection and final fitting are distinct: the selected estimator is refitted on the available combined history for the demo, while residual cutoffs are calibrated from saved forward OOF deviations.

## 2.3 Residual and unsupervised anomaly detection

Residual-based review compares an asking price with the model estimate and flags relative deviations outside calibrated limits. This is a prediction-error screening method, not a direct measure of fraud or incorrect pricing. A systematic shift in predictions can increase the number of flags, so flagged records require review and should be interpreted alongside the model’s evaluation results.

Kim et al. (2023) provide a useful contrast: their vehicle residual-value study uses a large Korean auto-finance transaction dataset and applies outlier methods during data cleaning, with expert-labelled cases used in an anomaly evaluation. It reports an improvement in prediction error after removing anomalous training transactions. The current project has a different aim and evidence: it retains valid price outliers, uses OOF residual percentiles to produce review flags, and has no verified anomaly labels. Kim et al.’s results therefore motivate careful treatment of unusual records but are not evidence that the current flags are accurate.

Local Outlier Factor (LOF) compares the local density of a record with that of its neighbours (Breunig et al., 2000). Here it uses vehicle age, engine capacity and mileage, without price. It identifies unusual vehicle profiles, a separate signal from asking-price deviation. Neither signal is ground truth, and the project does not report precision, recall or F1 as anomaly-detection performance.

## 2.4 Explainability

SHAP assigns additive feature-attribution values to model predictions (Lundberg and Lee, 2017). Global mean absolute values summarize contribution magnitude across an explained sample; local signed values show how the input features move one prediction relative to the explainer’s reference output. Fayyaz et al. (2025) also use SHAP in used-car price modelling, so this project does not claim SHAP itself as a novel contribution. Its role here is to make the selected model’s estimate more inspectable. SHAP does not explain the asking-price residual, the cutoff decision, seller intent or causality. A prediction explanation for a flagged listing must not be presented as an explanation of why it was flagged.

## 2.5 Research gap and project position

The literature shows prior Sri Lankan price-prediction prototypes, international comparisons of regression and tree-ensemble methods, and prior use of SHAP and outlier techniques in vehicle research. The defensible gap for this project is narrower than “no previous used-car prediction” or “no explainable vehicle model”: the reviewed local systems do not provide directly comparable evidence for this project’s two separate Sri Lankan listing periods, its later-period transfer question, or its integrated combination of price estimation, model-specific OOF residual review limits, price-independent LOF profile flags and prediction-level SHAP explanations. Available descriptions of some local studies do not disclose enough evaluation detail to assert that every method was absent. The project contributes an evaluated and reproducible screening prototype for these data, with explicit separation between prediction, review signals and explanation. It does not validate flags against expert labels or claim a new detection algorithm.

## 2.6 Conceptual framework

The framework prepares and evaluates price models, then produces two separate review signals: relative price-residual flags and LOF vehicle-profile flags. SHAP describes model predictions. Figure 4.1 shows how these stages fit into the implemented workflow.

# Chapter 3 – Requirements and Methodology

## 3.1 Research and development approach

The project uses quantitative model evaluation: compare regressors on chronological validation, expanding-window cross-validation and later-period listings, then review price residuals and unusual vehicle profiles. Python was selected because its libraries support the project’s data tables, preprocessing pipelines, tree models and explanations. Pandas handles tabular data, scikit-learn provides preprocessing, regressors and validation, XGBoost provides boosted trees, CatBoost provides categorical boosting, and SHAP explains predictions. A notebook and batch scripts suit this offline research workflow; a database or live service was outside the project scope. `run_project.py` runs the reproducible batch workflow; the optional command-line and Streamlit vehicle-check demos show the prototype.

The implemented work followed these stages: data inspection and cleaning, common-table preparation, model comparison and forward-CV analysis, anomaly review, SHAP analysis, and prototype/report preparation. **[AUTHOR INPUT: add the approved date-based project plan and weekly-log evidence, and explain any differences between the plan and work completed.]** The available project records do not establish stakeholder interviews or user acceptance testing.

## 3.2 Functional and non-functional requirements

**[AUTHOR REVIEW: reconcile these reconstructed requirements with the approved requirements specification, if one exists.]**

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
| NFR2 | Reproduce the project workflow from repository root | `run_project.py`, fixed random seeds and saved output structure | Completed on 18 December 2026; environment/data setup required |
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

The feature-free median baseline predicts the training-target median without vehicle features. Linear Regression is the simple feature-based baseline; the median provides a no-feature reference. The candidate comparison covers Linear Regression, Ridge Regression and their log-target variants; Random Forest with one-hot and combined make-model target encoding; XGBoost with one-hot and combined make-model target encoding; and CatBoost with separate make/model or combined make-model handling. Random Forest and XGBoost one-hot encode their standard categorical features; target encoding applies to the combined make-model field in the relevant variants. CatBoost handles categorical features natively. Vehicle-only and vehicle-plus-USD/LKR configurations are compared where implemented. Log-target models apply `log1p` during fitting and `expm1` to return predictions to LKR. The selected Random Forest uses combined make-model target encoding within the training pipeline; it is one global estimator, not a separate estimator for each pair. These candidate families provide a focused comparison of linear, bagged-tree and boosted-tree approaches; the study did not exhaustively test all algorithms (for example LightGBM or Elastic Net). A separate tuning experiment compared Random Forest minimum leaf sizes, XGBoost tree depths and CatBoost depths using five-fold forward-chaining CV; the latest Dataset 2 evaluation was not used to tune. Detailed fold and setting results are retained in `hyperparameter_tuning_results.csv`.

## 3.7 Evaluation design

The time split uses the first 80% of Dataset 1's distinct listing dates for training and its final 20% for chronological validation; same-day listings stay together. For the primary later-period test, the earlier 80% of Dataset 2's distinct listing dates is added to all Dataset 1 listings for development, and the latest 20% of Dataset 2 dates is evaluated. This produces 53,664 training listings and 4,082 evaluation listings. Five expanding-window forward-chaining folds on the development pool support model comparison; each fold predicts its next time block and never trains on that block. A separate transfer benchmark trains only on Dataset 1 and evaluates all Dataset 2 listings. This asks a different question and uses different training data. The demo model was selected after reviewing all evaluation variants, prioritising MAE on the latest Dataset 2 period to match the intended use when some earlier listings from that period are available. Since this latest-period result informed selection, it is selection evidence rather than an untouched final test. MAE, RMSE and R-squared are reported:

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

For Dataset 1 validation, the selected model's limits use pre-validation development-period OOF deviations; for the latest Dataset 2 evaluation, they use all development-period OOF deviations. Within each calibration pool, the 2.5th and 97.5th percentile limits are calculated for a make-model when at least 200 OOF residuals are available. Smaller or unseen groups use that pool's global limits. The demo applies the same rule to a separate set of 52,250 full-history forward-chaining OOF deviations and loads the saved thresholds at runtime rather than rerunning CV for each input. This makes a supported listing's price flag relative to its make-model's historical model errors, with a global fallback for sparse groups. The limits remain empirical review rules, not labelled optima or guarantees of correct detection.

LOF uses imputed and standardized vehicle age, engine capacity and mileage, with 35 neighbours and contamination set to 0.05; price is excluded. It compares a listing within its make-model group when the training group contains at least 100 rows, and otherwise uses the global training profile. SHAP TreeExplainer explains the selected Random Forest using 20 background rows from the same make-model when at least 100 development rows are available, and a global background otherwise. It explains 50 sampled later-period listings plus local examples including a Toyota Aqua and flagged listings. For a listing, the SHAP decomposition is:

```text
model prediction = reference prediction + Σ feature contributions
```

Global values are mean absolute contributions; local signed values show how features move a prediction relative to the reference. They are not discounts/additions to the asking price and do not explain the actual-minus-predicted residual directly.

# Chapter 4 – System Design and Implementation

## 4.1 Architecture

The workflow is implemented as Python modules around the cleaned notebook outputs. The notebook creates cleaned datasets and EDA evidence. Preparation scripts create the common vehicle table and monthly context table. A shared model module defines candidate pipelines and chronological folds; one evaluator produces a consolidated comparison and saves the selected model artifacts. Diagnostic modules calculate permutation importance/VIF, residual and LOF flags, SHAP summaries and figures. `run_project.py` runs the reproducible batch workflow in order. `vehicle_check_app.py` and `sample_vehicle_check.py` run the same selected-model vehicle check through a UI or terminal; saved research results are presented through the report figures and tables.

![Project architecture overview](project_architecture_overview.png)

*Figure 4.1. Implemented workflow from input datasets through modelling, evaluation, price-residual review, LOF profile review and SHAP explanation. Dataset 2 is evaluated as a separate later period.*

The cutoff explainer below illustrates how forward-chaining out-of-fold (OOF) deviations are collected and converted to percentile limits. “OOF” means each calibration prediction is generated for a time block excluded from that fold model's training data. The demo uses its saved full-history calibration row; it does not calculate new cutoffs from the submitted vehicle.

![Out-of-fold cutoff calibration explainer](oof_cutoff_calibration_explainer.png)

*Figure 4.2. OOF relative deviations are collected from chronological folds and their percentiles are used as separate evaluation and demo review limits. The figure explains calibration; it is not an additional model result.*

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

The batch workflow was run from the repository root and regenerated the processed tables, model results, diagnostics and figures on 18 December 2026. It requires both raw CSVs in `data/raw/` and the packages in `requirements.txt`. The command-line sample check and Streamlit prototype have also been run with example listings. The final submission should include the saved run log, environment details and selected screenshots as evidence; these user-run records should be retained with the submission evidence.

## 5.2 Required test-case evidence

The coursework brief expects testing evidence. The workflow and sample-check runs are recorded above. The implementation checks below were reviewed against the code and outputs; include the relevant excerpts or recorded assertions in the submitted evidence.

| Test | Expected result | Evidence / status |
|---|---|---|
| Full workflow with both raw datasets | Pipeline completes and expected outputs are written | Completed 18 December 2026; attach run log |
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
| Dataset 1 chronological validation | Feature-free median baseline | 5.144 | 10.954 | -0.071 |
| Dataset 1 chronological validation | Selected RF, vehicle + USD/LKR | 0.983 | 3.591 | 0.885 |
| Dataset 1 chronological validation | XGBoost make-model target encoding, vehicle-only | 0.957 | 3.535 | 0.888 |
| Combined forward CV, five-fold mean | XGBoost depth 8, vehicle + USD/LKR | 1.077 | 3.291 | 0.852 |
| Combined forward CV, five-fold mean | Selected RF, vehicle + USD/LKR | 1.158 | 3.432 | 0.831 |
| Dataset 1 training; full Dataset 2 test | Random Forest, vehicle + USD/LKR | 1.582 | 2.961 | 0.539 |
| Dataset 1 training; full Dataset 2 test | Selected RF, vehicle + USD/LKR | 1.664 | 3.099 | 0.495 |
| Dataset 1 training; full Dataset 2 test | CatBoost separate make/model, vehicle-only | 1.700 | 2.897 | 0.559 |
| Dataset 2 latest 20% of dates | Selected RF, vehicle + USD/LKR | 0.698 | 1.600 | 0.870 |
| Dataset 2 latest 20% of dates | XGBoost depth 8, vehicle + USD/LKR | 0.800 | 1.524 | 0.882 |
| Dataset 2 latest 20% of dates | Feature-free median baseline | 2.904 | 4.448 | -0.008 |

The selected RF is not the winner on every split or metric. XGBoost depth 8 with USD/LKR has the best mean forward-CV MAE (LKR 1.077m) and the best latest-period RMSE and R-squared (LKR 1.524m; 0.882), while the selected RF has the lowest latest-period MAE (LKR 0.698m). In the Dataset 1-only to full-Dataset-2 benchmark, ordinary Random Forest with USD/LKR has the lowest MAE (LKR 1.582m), while separate make/model CatBoost has the lowest RMSE (LKR 2.897m) and highest R-squared (0.559). These comparisons show that there is no single winner across all metrics and training pools. The demo selection reflects the project's emphasis on typical absolute price error for later-period estimates when earlier Dataset 2 listings are available. Because the latest-period scores informed selection, they are selection evidence, not an independent final test. All Dataset 2 comparisons are conditional on the adopted price conversion; a later, independently collected dataset is needed for stronger confirmation.

### Relationship to prior reported metrics

Reported scores in the related literature provide context, but they do not form a common leaderboard. Jayadeera and Jayamanne (2019) show model “scores” for online and Sri Lankan data, with rankings that change across sources; because the paper does not define those scores in a way that can be aligned confidently with our metrics, they are not treated as R-squared. Basnayaka’s (2023) “91% test accuracy” is likewise undefined. Ishak et al. (2024) report R-squared 0.822809 for their boosted decision tree before tuning and 0.874548 after random-sweep tuning, on a public used-car dataset assembled from worldwide listings and evaluated with a randomized 70/30 split. Fayyaz et al. (2025) report R-squared 0.8899 for stacking and 0.8890 for CatBoost after feature engineering on U.S. data. Kim et al. (2023) report percentage errors for Korean auto-finance residual-value predictions and separately use expert-labelled cases to evaluate anomaly methods and study outlier cleaning. Differences in geography, asking versus transaction/residual-value targets, currency and scale, sample construction, features, and validation prevent a defensible numerical ranking against this project’s LKR MAE/RMSE/R-squared. These studies are compared for methodology and research framing, not as like-for-like performance baselines.

Within the present experiment, the selected Random Forest has latest-period MAE LKR 0.698m (RMSE LKR 1.600m; R-squared 0.870); XGBoost has lower RMSE (LKR 1.524m) and higher R-squared (0.882) on the same 4,082 listings. The latest-period results informed selection, so they are selection evidence rather than an untouched final test. The Dataset 1-only to full-Dataset-2 transfer comparison uses a different training pool and has different metric winners. All Dataset 2 findings remain conditional on the adopted, unverified source-unit conversion. Stronger external comparison requires a harmonised independent dataset and aligned evaluation protocol.

![Model performance comparison](../outputs/figures/model_metrics_comparison.png)

*Figure 6.1. MAE, RMSE and R-squared across Dataset 1 validation, combined forward-chaining CV, the Dataset 1-to-full-Dataset-2 comparison and the latest-20%-of-Dataset-2 evaluation. Highlighting identifies each metric winner.*

The accompanying MAE profile helps show why the split definitions matter. For each model, the points are calculated on different listing groups and often different training pools; the lines are a comparison aid, not a continuous time-series trajectory. The strongest pattern is that the latest-period results improve markedly when early Dataset 2 examples are included in training. Conversely, the Dataset 1-only to full-Dataset-2 benchmark has higher errors for many models, consistent with weaker transfer when no Dataset 2 prices are used for training. Differences cannot be attributed to time alone because source composition and the Dataset 2 unit assumption also differ.

![MAE across evaluation setups](../outputs/figures/mae_across_evaluations.png)

*Figure 6.2. MAE across the four evaluation setups for ten model variants, with vehicle-only and vehicle-plus-USD/LKR configurations. Each point has its own training/evaluation split; connect the profiles as a visual comparison only, not a continuous trend.*

![All-model Dataset 2 actual versus predicted prices](../outputs/figures/all_models_dataset2_actual_vs_predicted.png)

*Figure 6.3. Actual versus predicted prices for all ten model variants on the same 4,082 latest-period Dataset 2 listings, using vehicle features plus USD/LKR. All panels use a 0–30 million LKR display range for readability; values outside the range are clipped, but remain included in the evaluation metrics. The dashed diagonal indicates a perfect estimate; the selected Random Forest is included.*

![Period feature comparison](../outputs/figures/dataset_period_distribution_comparison.png)

*Figure 6.4. Mean numeric feature levels across Dataset 1 training/validation and Dataset 2 early/latest periods. The lines compare four evaluation subsets; Dataset 1 and Dataset 2 are separate source periods, not a continuous trend.*

The four-period comparison shows that the input population changes between the available subsets. Mean vehicle age, mileage and engine capacity should be read alongside their differing group sizes and source periods; the connecting lines help compare levels but do not imply monthly observations between Dataset 1 and Dataset 2. For example, Dataset 2's early and latest date blocks are closer in time to each other than either is to Dataset 1, yet the gap between sources is still long and not sampled continuously.

## 6.3 Model tuning and make-model training strategy

Tuning evidence was generated using the five expanding-window forward-CV folds on the combined development pool, not the latest Dataset 2 evaluation. The tested settings were Random Forest `min_samples_leaf` values 2, 5 and 10; XGBoost depths 3, 6 and 8; and CatBoost depths 4, 6 and 8, for the tested categorical variants. Within the settings compared, `min_samples_leaf=2` had the lowest mean CV MAE for both Random Forest variants, `max_depth=8` for both XGBoost variants, and `depth=8` for CatBoost with combined make-model native handling; separate make/model CatBoost selected depth 8 as well. These are best among the tested candidates, not proof of a global optimum. The selected RF's mean forward-CV MAE is LKR 1.158m; the ordinary one-hot RF's is LKR 1.681m. The full fold-level results and variability are retained in the tuning CSV.

![Hyperparameter tuning comparison](../outputs/figures/hyperparameter_tuning_comparison.png)

*Figure 6.5. Forward-CV MAE means and fold variation for the tested Random Forest, XGBoost and CatBoost settings. The latest Dataset 2 period was not used to choose the settings.*

The make-model training-strategy experiment evaluates all 4,082 latest-period listings in every bar. Only the training pool changes: Dataset 1 alone versus Dataset 1 plus early Dataset 2, and within each pool either all make-model groups or only groups with at least 30 training listings. Adding early Dataset 2 data reduces latest-period MAE substantially for the three combined make-model candidates shown (approximately LKR 1.69m to 0.70m for target-encoded Random Forest; 1.85m to 0.73m for target-encoded XGBoost; and 2.01m to 0.95m for native make-model CatBoost). Applying the 30-listing filter to training worsens MAE relative to retaining all groups in each pool (approximately 1.69m to 1.78m for Dataset 1-only RF, and 0.70m to 1.14m for the combined-pool RF). This supports retaining rare groups in the selected workflow; it does not establish that every rare group's individual estimate is accurate. Crucially, the evaluation listings are never filtered by the 30-listing rule.

![Make-model training strategies](../outputs/figures/make_model_training_strategy_comparison.png)

*Figure 6.6. The same full latest-period Dataset 2 evaluation is compared across three combined make-model models and four training strategies. The 30+ rule is applied to training records only; all 4,082 evaluation listings remain included in every strategy.*

## 6.4 Anomaly review results

The selected Random Forest uses make-model-specific 2.5th and 97.5th percentile limits when a calibration group has at least 200 OOF residuals; smaller groups use the matching global fallback. Dataset 1 validation limits use pre-validation OOF rows, the latest Dataset 2 evaluation uses development-period OOF rows, and the demo uses a separate full-history calibration of 52,250 OOF predictions. For Toyota Aqua, the saved demo limits are -22.6% and +32.2%, estimated from 1,383 OOF rows. The global fallback is -54.8% and +48.4%. Thus, the sample listing discussed earlier at +39.2% would fall outside the Aqua-specific high limit while remaining inside the global fallback range. This is a peer-relative review alert, not evidence that its asking price is unfair or incorrect.

On the 4,082 latest-period Dataset 2 listings, the updated checks flag 80 low and 129 high asking prices; LOF flags 286 unusual vehicle profiles. On Dataset 1 chronological validation, they flag 190 low and 270 high prices; LOF flags 520 unusual profiles. The thresholds and profiles use make-model comparisons when support is sufficient and global fallbacks otherwise. Since no verified anomaly labels exist, these counts do not measure detector accuracy; no precision, recall or F1 score is claimed.
![Anomaly review summary](../outputs/figures/anomaly_detection_comparison.png)

*Figure 6.7. Shares of make-model-aware price and vehicle-profile review signals; sparse groups use global fallbacks. These rates do not measure detection correctness.*

## 6.5 Feature diagnostics

VIF, Pearson correlations and permutation importance were used as diagnostics, not as automatic feature-selection rules. The correlation matrix and VIF were calculated for the four numeric inputs—vehicle age, engine capacity, mileage and USD/LKR—using the 53,664-row development training pool (Dataset 1 plus early Dataset 2); the latest Dataset 2 test period was excluded. Vehicle age and mileage had the largest pairwise correlation (0.63), while the maximum VIF was 1.87. These values do not indicate strong multicollinearity in the numeric inputs. The permutation-importance panel is measured separately on the latest Dataset 2 test listings and shows how shuffling each feature changes MAE.

![Feature diagnostics](../outputs/figures/selected_model_feature_diagnostics.png)

*Figure 6.8. Selected-model permutation importance on the latest Dataset 2 test and VIF diagnostics for numeric features in the development training pool. Importance indicates model reliance, not causal influence.*

![Numeric-feature correlation heatmap](../outputs/figures/numeric_feature_correlation_heatmap.png)

*Figure 6.9. Pearson correlations among numeric features in the development training pool. Vehicle age and mileage have the strongest pairwise correlation (0.63); the other pairwise values are smaller in magnitude.*

## 6.6 SHAP results

For the selected Random Forest, the 50-listing global SHAP sample had the largest mean absolute contributions for combined make-model (about LKR 1.58m), vehicle age (LKR 1.46m), USD/LKR (LKR 0.86m) and transmission (LKR 0.73m). These values summarize contribution magnitudes for that sample; they are not causal price changes or effects on the asking price. In the separate latest-period permutation test, shuffling USD/LKR produced no measured MAE increase (0 LKR in the saved output), while make-model, age and engine capacity produced the largest increases. This does not mean USD/LKR was omitted from model fitting: it was an input, but the permutation diagnostic did not find measurable added accuracy from it on that particular evaluation sample. SHAP and permutation importance answer different questions and use different reference contexts.

The local example uses a specific Toyota Aqua listing dated 2 February 2025 (2012 model year, 1,500 cc, 143,000 km, automatic hybrid; asking price LKR 7.095m; model estimate about LKR 7.093m), selected because it was within the peer-relative price limits. Its SHAP reference is about LKR 6.477m: the expected model output for a seeded sample of 20 Toyota Aqua background listings. Signed TreeSHAP contributions bridge that peer reference to this listing's estimate. In the demo, the reference and contributions are recalculated using the input's make-model background when sufficient examples exist; sparse groups use the global background. SHAP explains the estimate, not why a seller chose the asking price or why a price flag was raised.

![SHAP results](../outputs/figures/shap_model_explanations.png)

*Figure 6.10. Global contribution magnitudes and local explanations from the selected Random Forest. SHAP explains the estimate, not anomaly status or seller intent.*

# Chapter 7 – Discussion

## 7.1 RQ1: expected asking-price estimation

Feature-based models generally improved on the feature-free median baseline, although no model was best on every metric and split. The selected model is Random Forest with combined make-model target encoding and USD/LKR, chosen after reviewing all variants and splits and prioritising latest-period MAE. This is a practical choice for the stated use case, not a claim of universal superiority: XGBoost depth 8 with USD/LKR leads forward-CV MAE and latest-period RMSE/R-squared, while the selected RF leads latest-period MAE; the separate Dataset 1-only to full-Dataset-2 comparison has different winners again. The MAE profile shows why a single ranking is insufficient. In particular, adding early Dataset 2 listings to the training pool substantially lowers latest-period MAE, while rates do not improve all candidates consistently. Because the latest-period scores informed selection, they are selection evidence and not an independent final test. The demo model is subsequently refitted on the full combined table; the reported latest-period score is therefore not a score for that final all-data fit.

USD/LKR is the only market-context model input. It is included as listing-month context, but adding it does not improve every model or split; the selected model's latest-period permutation importance for the rate is zero. This result is specific to that sample and is not evidence of a causal price effect or a general finding that exchange rates do not matter. Import-policy labels and DMT counts remain context-only and are excluded from model inputs. No controlled policy-feature comparison is included in the final ten-model results, so the report does not claim that policy categories were empirically shown to reduce accuracy.

## 7.2 RQ2: price residuals and profile anomaly signals

The residual method flags asking prices outside make-model OOF percentile limits when enough peer listings are available, and uses global limits for sparse groups. LOF separately compares age/engine/mileage profiles within a supported make-model group, with a global fallback. Counts and overlap describe what the methods return, not whether they are correct. This differs from work such as Kim et al. (2023), where expert-labelled cases supported an anomaly evaluation and outlier removal was studied as a data-cleaning intervention. No equivalent ground truth is available here; consequently, flag effectiveness cannot be quantified and no precision, recall or F1 is reported. A next study should have domain reviewers assess a stratified sample of flagged and unflagged listings against documented criteria, ideally with independent adjudication.

## 7.3 RQ3: contributing features and temporal behaviour

Combined make-model and vehicle age had the largest mean absolute SHAP contributions in the selected-model sample; make-model, age and engine capacity were also prominent in the latest-period permutation diagnostic. These are measures of model reliance and attribution, not causal effects. The Toyota Aqua example uses a 20-row background drawn from Aqua listings, so its reference is a typical model output for that make-model group rather than the overall fleet. Signed TreeSHAP values sum from that reference to the listing's estimate. The demo selects the background by input make-model when at least 100 examples are available, with a global fallback for smaller groups. This explains the estimate only and does not explain the residual flag or cutoff.

The results also show a substantial difference between Dataset 1-only transfer to all Dataset 2 and evaluation after early Dataset 2 records are included in training. That is evidence that training-pool composition matters for these samples, not proof that exchange rates or any single market event caused the difference. Separate collection sources, price conversion assumptions and make-model coverage are plausible contributors. The short, non-contiguous periods do not support a continuous market trend or causal conclusion. More recent harmonised listings and a genuinely prospective evaluation are needed to establish how well the workflow generalises.

## 7.4 Methodological reflection

The project retains unusual prices except for clearly invalid records, because extreme prices are relevant to the research. It also keeps preprocessing inside each training pipeline and evaluates Dataset 2 separately. However, without verified labels, the workflow cannot measure anomaly-detector accuracy. Some implausible make/model-year combinations may also remain because identity-specific year checks were not implemented.

# Chapter 8 – Conclusion and Recommendations

## 8.1 Conclusion

This project implemented a reproducible pipeline to estimate used-car asking prices, generate relative price-deviation review flags, detect unusual vehicle profiles with LOF and explain model estimates with SHAP. After reviewing all evaluation variants, the project selected Random Forest with combined make-model target encoding and USD/LKR for the demo, prioritising MAE on the latest Dataset 2 period. XGBoost depth 8 with USD/LKR leads forward-CV MAE and latest-period RMSE/R-squared, while the selected RF leads latest-period MAE. The latest-period results informed selection, so independent later-period evaluation is still needed.

The system is a research screening prototype. Dataset 2 outcomes depend on an undocumented source-unit conversion; the datasets cover short, separate periods; anomaly labels are unavailable; and SHAP explains estimates rather than price deviations. Flags are candidates for review, not judgements that a listing is false, fraudulent or unfair.

The project completed data preparation, model comparison, make-model-aware review signals with global fallbacks, SHAP prediction explanations and later-period evaluation. The main unresolved research needs are verified anomaly review labels and independent evaluation on new, harmonised data.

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

Fayyaz, I., Ali, G.G.M.N. and Khairunnesa, S.S. (2025) ‘Advanced feature engineering and machine learning techniques for high accurate price prediction of heterogeneous pre-own cars’, *Vehicles*, 7(3), article 94. Available at: https://www.mdpi.com/2624-8921/7/3/94 (Accessed: 18 December 2026).

Government of Sri Lanka (2024–2026) *Vehicle import and duty gazettes*. Available at: [Gazette 2415-35](https://documents.gov.lk/view/extra-gazettes/2024/12/2415-35_E.pdf), [Gazette 2421-04](https://documents.gov.lk/view/extra-gazettes/2025/1/2421-04_E.pdf), [Gazette 2421-44](https://documents.gov.lk/view/extra-gazettes/2025/1/2421-44_E.pdf), [Gazette 2488-56](https://documents.gov.lk/view/egz/2026/5/2488-56_E.pdf) and [Treasury acts and gazettes](https://www.treasury.gov.lk/acts-gazettes-circulars) (Accessed: 13 December 2026).

ivantha (n.d.) *Sri Lanka Vehicle Ads dataset*. Kaggle. Available at: [dataset page](https://www.kaggle.com/datasets/ivantha/sri-lanka-vehicle-ads-dataset) (Accessed: 13 December 2026).

Ishak, A.A., Othman, Z. and Ahmad, S.S.S. (2024) ‘A comparative study on used car price prediction model’, *Journal of the Society of Automotive Engineers Malaysia*, 8(1), pp. 41–61. Available at: https://jsaem.my/index.php/journal/article/download/257/235/252 (Accessed: 18 December 2026).

Jayadeera, T.P. and Jayamanne, D.J. (2019) ‘Fair price prediction system for used cars in Sri Lanka using machine learning and robotic process automation’, in *International Conference on Business Innovation (ICOBI)*. Sri Lanka: NSBM Green University, pp. 248–253. Available at: [paper PDF](https://dspaceapi.nsbm.ac.lk/server/api/core/bitstreams/ad91040b-31d2-4859-b8a7-51f2def56c7d/content) (Accessed: 13 December 2026).


Kim, M. et al. (2023) ‘Trustworthy residual vehicle value prediction for auto finance’, *AI Magazine*, 44(4), pp. 394–405. Available at: https://onlinelibrary.wiley.com/doi/full/10.1002/aaai.12136 (Accessed: 18 December 2026).

Lundberg, S.M. and Lee, S.-I. (2017) ‘A unified approach to interpreting model predictions’, in *Advances in Neural Information Processing Systems 30*, pp. 4765–4774. Available at: [full-text PDF](https://proceedings.neurips.cc/paper_files/paper/2017/file/8a20a8621978632d76c43dfd28b67767-Paper.pdf) (Accessed: 13 December 2026).

prasadnirmal (n.d.) *Sri Lankan Second Vehicle/Car Price dataset*. Kaggle. Available at: [dataset page](https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset) (Accessed: 13 December 2026).

# Appendices

## Appendix A – Reproducibility and installation guide

The workflow is run from the repository root with `python run_project.py`. It requires `vehicles.csv` and `car_price_dataset.csv` in `data/raw/` and dependencies from `requirements.txt`. It executes the cleaning/EDA notebook to a separate output copy and then runs preparation, consolidated model evaluation, diagnostics, anomaly analysis, SHAP and plotting. The CLI sample check is run with `python src/apps/sample_vehicle_check.py`; the Streamlit vehicle UI is launched with `python -m streamlit run src/apps/vehicle_check_app.py`. Raw source data are not committed to the repository.

## Appendix B – Output evidence index

| Evidence | Location | Use in report |
|---|---|---|
| Consolidated model evaluation | `outputs/results/model_evaluation/model_evaluation_results.csv` | Candidate, configuration, split/fold and metric results |
| Make-model split coverage | `outputs/results/model_evaluation/make_model_split_coverage.csv` | Distinct pair counts and seen/unseen evaluation coverage |
| Period feature summary | `outputs/results/data_diagnostics/period_feature_summary.csv` | Mean values and row counts used to draw Figure 6.4 |
| All-model latest-period predictions | `outputs/results/model_evaluation/dataset2_latest20_all_model_predictions.csv` | Matched listing-level predictions for the ten-model comparison figure |
| Hyperparameter tuning results | `outputs/results/model_evaluation/hyperparameter_tuning_results.csv` | Forward-CV scores for tested tree settings |
| Selected-model predictions | `outputs/results/model_evaluation/selected_model_evaluation_predictions.csv` | OOF/evaluation estimates used in residual analysis |
| Anomaly counts and overlap | `outputs/results/anomaly_detection/anomaly_detection_summary.csv` | Residual and LOF summary |
| Calibrated thresholds | `outputs/results/anomaly_detection/residual_thresholds.csv` | Cutoff explanation |
| Listing-level flags | `outputs/results/anomaly_detection/price_anomaly_candidates.csv` | Example candidate review |
| Permutation importance and VIF | `outputs/results/feature_diagnostics/` | Feature diagnostics |
| Global/local SHAP tables | `outputs/results/shap/` | Prediction explanations |
| Static result figures | `outputs/figures/` | Figures 6.1-6.10: model metrics, actual-versus-predicted, MAE profiles, period means, tuning, training strategies, anomaly review, feature diagnostics, correlation heatmap and SHAP |
| Architecture and calibration figures | `reports/` | Figures 4.1-4.2: implemented workflow and OOF cutoff-calibration explanation |

## Appendix C – Student evidence still to add

1. **[AUTHOR INPUT]** Current RGU/IIT title page, declaration and AI-use statement.
2. **[AUTHOR INPUT]** Approved project plan/Gantt chart, risk register and weekly project log.
3. **[AUTHOR INPUT]** Final requirements specification and traceability from requirements to test cases.
4. **[AUTHOR INPUT]** Executed functional and non-functional test records, including actual outcomes.
5. **[AUTHOR INPUT]** Screenshots of notebook EDA, vehicle-check prototype, CLI sample check and representative outputs if required.
6. **[AUTHOR INPUT]** Installation/user guide screenshots and viva demonstration plan.
7. **[AUTHOR INPUT]** Personal learning-outcome and LEPSI reflection.
8. **[AUTHOR REVIEW]** Verify dataset and government-source references, citations and access dates.
9. **[AUTHOR ACTION]** Refresh the table of contents, lists of figures/tables, page numbering and word count.

