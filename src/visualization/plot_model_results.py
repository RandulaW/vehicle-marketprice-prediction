"""Create compact figures from the consolidated evaluation outputs."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.modeling.model_workflow import (
    DATA_PATH, SELECTED_CONFIGURATION, SELECTED_MODEL, add_make_model,
    split_dataset1, split_dataset2,
)


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "outputs" / "results"
FIGURES = ROOT / "outputs" / "figures"
EVALUATION_PATH = RESULTS / "model_evaluation" / "model_evaluation_results.csv"
TUNING_PATH = RESULTS / "model_evaluation" / "hyperparameter_tuning_results.csv"
ALL_MODEL_PREDICTIONS_PATH = RESULTS / "model_evaluation" / "dataset2_latest20_all_model_predictions.csv"
IMPORTANCE_PATH = RESULTS / "feature_diagnostics" / "feature_permutation_importance.csv"
VIF_PATH = RESULTS / "feature_diagnostics" / "numeric_feature_vif.csv"
CORRELATION_PATH = RESULTS / "feature_diagnostics" / "feature_collinearity.csv"
PERIOD_SUMMARY_PATH = RESULTS / "data_diagnostics" / "period_feature_summary.csv"
ANOMALY_PATH = RESULTS / "anomaly_detection" / "anomaly_detection_summary.csv"
GLOBAL_SHAP_PATH = RESULTS / "shap" / "shap_global_importance.csv"
LOCAL_SHAP_PATH = RESULTS / "shap" / "shap_local_explanations.csv"
THRESHOLD_PATH = RESULTS / "anomaly_detection" / "residual_thresholds.csv"
NAVY = "#315E82"
TEAL = "#91AFC6"
COPPER = "#4E79A7"
PLUM = "#7299B6"
LIGHT_BLUE = "#A9C7DD"
MID_BLUE = "#3F6F92"
WINNER_AMBER = "#D18B2C"
MODEL_LABELS = {
    "Linear Regression": "Linear\nRegression",
    "Ridge Regression": "Ridge\nRegression",
    "Log-target Linear Regression": "Log-target Linear\nRegression",
    "Log-target Ridge Regression": "Log-target Ridge\nRegression",
    "Random Forest": "Random Forest\n(one-hot)",
    "Random Forest (make-model target encoding)":
        "Random Forest\n(make-model target encoding)",
    "XGBoost depth 8": "XGBoost\n(one-hot)",
    "XGBoost depth 8 (make-model target encoding)":
        "XGBoost\n(make-model target encoding)",
    "CatBoost separate make/model": "CatBoost",
    "CatBoost make-model": "CatBoost\n(make-model native handling)",
}


def label_bar_values(ax, bars, *, horizontal: bool, fmt: str, fontsize: float) -> None:
    """Add compact numeric values at the ends of the bars."""
    for bar in bars:
        value = bar.get_width() if horizontal else bar.get_height()
        if not np.isfinite(value):
            continue
        if horizontal:
            ax.annotate(
                fmt.format(value),
                xy=(value, bar.get_y() + bar.get_height() / 2),
                xytext=(3 if value >= 0 else -3, 0),
                textcoords="offset points",
                ha="left" if value >= 0 else "right",
                va="center",
                fontsize=fontsize,
            )
        else:
            ax.annotate(
                fmt.format(value),
                xy=(bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 2 if value >= 0 else -2),
                textcoords="offset points",
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=fontsize,
            )


def make_model_strategy_plot(results: pd.DataFrame) -> None:
    if "training_strategy" not in results:
        return
    colors = {
        "Dataset 1 only; all pairs": "#B8CCDC",
        "Dataset 1 + early Dataset 2; all pairs": "#789AB5",
        "Dataset 1 only; at least 30 training rows per pair": "#46769B",
        "Dataset 1 + early Dataset 2; at least 30 training rows per pair": "#244D6B",
    }
    groups = [
        ("Random Forest (make-model target encoding)", "B: vehicle + USD/LKR"),
        ("XGBoost depth 8 (make-model target encoding)", "B: vehicle + USD/LKR"),
        ("CatBoost make-model", "B: vehicle + USD/LKR"),
    ]
    strategy_labels = {
        "Random Forest (make-model target encoding)": "Random Forest\n(target encoding)",
        "XGBoost depth 8 (make-model target encoding)": "XGBoost\n(target encoding)",
        "CatBoost make-model": "CatBoost\n(make-model native handling)",
    }
    test_eval = "Dataset 2 later-period test (latest 20% dates)"
    strategies = [
        "Dataset 1 only; all pairs",
        "Dataset 1 + early Dataset 2; all pairs",
        "Dataset 1 only; at least 30 training rows per pair",
        "Dataset 1 + early Dataset 2; at least 30 training rows per pair",
    ]
    legend_labels = {
        strategies[0]: "Train: Dataset 1 | all make/model groups",
        strategies[1]: "Train: Dataset 1 + early Dataset 2 | all groups",
        strategies[2]: "Train: Dataset 1 | groups with 30+ listings",
        strategies[3]: "Train: Dataset 1 + early Dataset 2 | groups with 30+ listings",
    }
    subset = results.loc[results["evaluation"].eq(test_eval)]
    fig, ax = plt.subplots(figsize=(15, 8.5))
    standard_test = results.loc[
        results["training_strategy"].eq("Standard model evaluation")
        & results["evaluation"].eq(test_eval)
        & results["configuration"].eq("B: vehicle + USD/LKR")
    ].set_index("model")["mae_lkr"]
    groups.sort(key=lambda item: standard_test.get(item[0], float("inf")))
    positions = np.arange(len(groups)) * 1.6
    height = .26
    offsets = np.linspace(-.39, .39, len(strategies))
    for offset, strategy in zip(offsets, strategies):
        values = []
        for model, configuration in groups:
            row = subset.loc[
                subset["training_strategy"].eq(strategy)
                & subset["model"].eq(model)
                & subset["configuration"].eq(configuration)
            ]
            values.append(float(row.iloc[0]["mae_lkr"]) / 1e6 if not row.empty else np.nan)
        bars = ax.barh(positions + offset, values, height=height,
                       color=colors[strategy], label=legend_labels[strategy])
        label_bar_values(ax, bars, horizontal=True, fmt="{:.2f}", fontsize=7)
    ax.set_yticks(positions, [strategy_labels[item[0]] for item in groups], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("MAE (LKR millions)")
    ax.margins(x=.12)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#D9E1E8", linewidth=.7)
    if not subset.empty:
        test_rows = int(subset["evaluation_rows"].iloc[0])
        full_rows = int(results.loc[
            results["evaluation"].eq("Dataset 2 later-period test (latest 20% dates)"),
            "evaluation_rows",
        ].iloc[0])
        coverage = test_rows / full_rows
        fig.suptitle(
            "Combined make-model training strategies | Vehicle features + USD/LKR",
            y=.99, fontsize=15,
        )
        ax.set_title(
            f"Evaluation: all {test_rows:,} listings in Dataset 2's latest 20% chronological test split; "
            "the 30+ rule applies to training only",
            fontsize=10, pad=12,
        )
    else:
        fig.suptitle(
            "Combined make-model training strategies | Vehicle features + USD/LKR",
            y=.99, fontsize=15,
        )
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, title="Training data used", loc="lower center",
               bbox_to_anchor=(.5, .015), ncol=2, frameon=False, fontsize=9, title_fontsize=9)
    fig.tight_layout(rect=(0, .12, 1, .94))
    fig.savefig(FIGURES / "make_model_training_strategy_comparison.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def model_metrics_grid(results: pd.DataFrame) -> None:
    if "training_strategy" in results:
        results = results.loc[results["training_strategy"].eq("Standard model evaluation")]
    evaluations = [
        "Dataset 1 chronological validation",
        "Combined forward-chaining CV mean (5 folds)",
        "Dataset 1 training; full Dataset 2 test",
        "Dataset 2 later-period test (latest 20% dates)",
    ]
    metrics = [
        ("mae_lkr", "MAE", 1e6, "LKR millions"),
        ("rmse_lkr", "RMSE", 1e6, "LKR millions"),
        ("r2", "R²", 1, "Score"),
    ]
    models = list(MODEL_LABELS)
    labels = [MODEL_LABELS[model] for model in models]
    fig, axes = plt.subplots(len(evaluations), 3, figsize=(27, 22))
    for row, evaluation in enumerate(evaluations):
        for col, (metric, metric_name, divisor, unit) in enumerate(metrics):
            ax = axes[row, col]
            scores = results.loc[results["evaluation"].eq(evaluation)]
            baseline = scores.loc[scores["model"].eq("Median baseline")]
            if metric in {"mae_lkr", "rmse_lkr"}:
                winner = scores.loc[scores[metric].idxmin()]
            else:
                winner = scores.loc[scores[metric].idxmax()]
            x = np.arange(len(models) + 1)
            if not baseline.empty:
                baseline_bar = ax.bar(
                    0, baseline.iloc[0][metric] / divisor, width=.55,
                    color=(WINNER_AMBER if winner["model"] == "Median baseline" else "#9AA3AB"),
                    label="Feature-free median",
                )
                label_bar_values(
                    ax, baseline_bar, horizontal=False, fmt="{:.2f}", fontsize=6
                )
            for offset, config, color, name in [
                (-.18, "A: vehicle-only", LIGHT_BLUE, "Vehicle-only"),
                (.18, "B: vehicle + USD/LKR", MID_BLUE, "Vehicle + USD/LKR"),
            ]:
                heights, is_winner = [], []
                for model in models:
                    match = scores.loc[scores["model"].eq(model)
                                       & scores["configuration"].eq(config)]
                    heights.append(match.iloc[0][metric] / divisor if not match.empty else np.nan)
                    is_winner.append(
                        not match.empty
                        and match.iloc[0]["model"] == winner["model"]
                        and match.iloc[0]["configuration"] == winner["configuration"]
                    )
                bar_colors = [WINNER_AMBER if best else color for best in is_winner]
                bars = ax.bar(x[1:] + offset, heights, width=.36, color=bar_colors,
                              label=name if row == 0 and col == 0 else None)
                label_bar_values(
                    ax, bars, horizontal=False, fmt="{:.2f}", fontsize=6
                )
                for bar, best in zip(bars, is_winner):
                    if best:
                        bar.set_linewidth(0)
            ax.set_title(f"{evaluation}\n{metric_name}", fontsize=11)
            ax.set_ylabel(unit, fontsize=8)
            ax.set_xticks(x, ["Median\nbaseline", *labels], rotation=35, ha="right", fontsize=7)
            ax.grid(axis="y", alpha=.2)
            ax.margins(y=.13)
            if metric == "r2":
                ax.axhline(0, color="#555555", linewidth=.7)
    from matplotlib.patches import Patch
    handles = [Patch(color="#9AA3AB", label="Feature-free median baseline"),
               Patch(color=LIGHT_BLUE, label="Vehicle-only"),
               Patch(color=MID_BLUE, label="Vehicle + USD/LKR"),
               Patch(color=WINNER_AMBER, label="Best score")]
    fig.legend(handles, [h.get_label() for h in handles], loc="upper center", bbox_to_anchor=(.5, .95),
               ncol=4, frameon=False, fontsize=11)
    fig.suptitle("Model results across time-based splits: MAE, RMSE and R2", y=.995, fontsize=18)
    fig.tight_layout(rect=(0, .04, 1, .90))
    fig.savefig(FIGURES / "model_metrics_comparison.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def mae_evaluation_pattern_plot(results: pd.DataFrame) -> None:
    """Show how each model's MAE changes across distinct evaluation setups."""
    if "training_strategy" in results:
        results = results.loc[results["training_strategy"].eq("Standard model evaluation")]
    evaluations = [
        "Dataset 1 chronological validation",
        "Combined forward-chaining CV mean (5 folds)",
        "Dataset 1 training; full Dataset 2 test",
        "Dataset 2 later-period test (latest 20% dates)",
    ]
    model_specs = [
        (model, MODEL_LABELS[model]) for model in MODEL_LABELS
    ]
    tick_labels = [
        "D1\nvalidation",
        "Combined\nforward CV",
        "D1 train; full\nD2 test",
        "Combined train;\nD2 latest 20%",
    ]
    fig = plt.figure(figsize=(18, 11.5))
    grid = fig.add_gridspec(3, 4, hspace=.7, wspace=.28)
    axes = [
        fig.add_subplot(grid[row, col])
        for row in range(2)
        for col in range(4)
    ]
    axes.extend([fig.add_subplot(grid[2, col]) for col in (1, 2)])
    positions = np.arange(len(evaluations))
    plotted_max = 0.0
    for ax, (model, title) in zip(axes, model_specs):
        model_rows = results.loc[
            results["model"].eq(model) & results["evaluation"].isin(evaluations)
        ]
        for configuration, color, label in [
            ("A: vehicle-only", LIGHT_BLUE, "Vehicle-only"),
            ("B: vehicle + USD/LKR", MID_BLUE, "Vehicle + USD/LKR"),
        ]:
            scores = model_rows.loc[model_rows["configuration"].eq(configuration)]
            values = [
                (float(scores.loc[scores["evaluation"].eq(evaluation), "mae_lkr"].iloc[0]) / 1e6
                 if not scores.loc[scores["evaluation"].eq(evaluation)].empty else np.nan)
                for evaluation in evaluations
            ]
            plotted_max = max(plotted_max, float(np.nanmax(values)))
            ax.plot(positions, values, marker="o", linewidth=2.0,
                    markersize=5, color=color, label=label)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(positions, tick_labels, fontsize=8)
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
    for ax in axes:
        ax.set_ylim(0, plotted_max * 1.08)
    for ax in (axes[0], axes[4], axes[8]):
        ax.set_ylabel("MAE (LKR millions)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .90),
               ncol=2, frameon=False, fontsize=11)
    fig.suptitle("MAE across evaluation setups", y=.985, fontsize=18)
    fig.text(.5, .94, "Each point uses a different split and training pool",
             ha="center", fontsize=12)
    fig.subplots_adjust(left=.055, right=.99, bottom=.075, top=.80)
    fig.savefig(FIGURES / "mae_across_evaluations.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def hyperparameter_tuning_plot(results: pd.DataFrame) -> None:
    means = results.loc[results["result_type"].eq("cv_mean")].copy()
    model_specs = [
        ("Random Forest (one-hot)", "Random Forest (one-hot): min_samples_leaf"),
        ("Random Forest (make-model target encoding)", "Random Forest (target encoded): min_samples_leaf"),
        ("XGBoost", "XGBoost: max_depth"),
        ("CatBoost make-model", "CatBoost: depth"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharey=True)
    for ax, (model, title) in zip(axes.flat, model_specs):
        rows = means.loc[means["model"].eq(model)].sort_values("value")
        x = np.arange(len(rows))
        y = rows["mae_lkr"].to_numpy() / 1e6
        error = rows["mae_std_lkr"].to_numpy() / 1e6
        ax.errorbar(x, y, yerr=error, color=MID_BLUE, ecolor=TEAL,
                    marker="o", markersize=7, linewidth=2, capsize=4)
        best = rows["best_setting_for_model"].to_numpy(dtype=bool)
        ax.scatter(x[best], y[best], color=WINNER_AMBER, s=65, zorder=4)
        ax.set_xticks(x, rows["value"].astype(int).astype(str))
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Setting value")
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean CV MAE (LKR millions)")
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color=MID_BLUE, marker="o", label="Setting mean; bars show +/- 1 fold SD"),
        Line2D([0], [0], color=WINNER_AMBER, marker="o", linestyle="None",
               label="Lowest mean MAE within model"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .94),
               ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Tree-model settings compared with five-fold forward CV", y=.99, fontsize=16)
    fig.tight_layout(rect=(0, .02, 1, .88))
    fig.savefig(FIGURES / "hyperparameter_tuning_comparison.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def all_models_prediction_grid(predictions: pd.DataFrame) -> None:
    """Plot every candidate on the same latest-period listings and axes."""
    evaluation = "Dataset 2 later-period test (latest 20% dates)"
    test = predictions.loc[
        predictions["evaluation"].eq(evaluation)
        & predictions["configuration"].eq(SELECTED_CONFIGURATION)
    ].copy()
    expected_models = list(MODEL_LABELS)
    present_models = set(test["model"].unique())
    missing_models = [name for name in expected_models if name not in present_models]
    if missing_models:
        raise ValueError(
            "All-model prediction plot is missing: " + ", ".join(missing_models)
        )

    reference_ids = None
    reference_actual = None
    for model_name in expected_models:
        rows = test.loc[test["model"].eq(model_name)].sort_values("row_id")
        row_ids = rows["row_id"].to_numpy()
        actual_values = rows["actual_lkr"].to_numpy()
        if len(row_ids) != len(np.unique(row_ids)):
            raise ValueError(f"Duplicate listing predictions found for {model_name}.")
        if reference_ids is None:
            reference_ids = row_ids
            reference_actual = actual_values
        elif not np.array_equal(reference_ids, row_ids):
            raise ValueError("Candidate predictions do not cover identical test listings.")
        elif not np.array_equal(reference_actual, actual_values):
            raise ValueError("Candidate rows have inconsistent actual prices.")

    limit = 30.0
    fig, axes = plt.subplots(
        3, 4, figsize=(22, 15), sharex=True, sharey=True,
    )
    panel_positions = [
        *[(row, column) for row in (0, 1) for column in range(4)],
        (2, 1), (2, 2),
    ]
    for (row_index, column_index), model_name in zip(panel_positions, expected_models):
        ax = axes[row_index, column_index]
        rows = test.loc[test["model"].eq(model_name)]
        actual = rows["actual_lkr"].to_numpy() / 1e6
        predicted = rows["predicted_lkr"].to_numpy() / 1e6
        ax.scatter(actual, predicted, s=8, alpha=.2, color=NAVY, linewidths=0)
        ax.plot([0, limit], [0, limit], linestyle="--", color="#6F7E8C",
                linewidth=1.1)
        label = MODEL_LABELS[model_name].replace("\n", " ")
        if model_name == SELECTED_MODEL:
            label += " (selected)"
        mae = float(np.mean(np.abs(actual - predicted)))
        ax.set_title(f"{label}\nMAE: LKR {mae:.2f}m", fontsize=9, pad=5)
        ax.set_xlim(0, limit)
        ax.set_ylim(0, limit)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Actual asking price (LKR millions)", fontsize=7.5, labelpad=3)
        ax.set_ylabel("Predicted asking price (LKR millions)", fontsize=7.5, labelpad=3)
        ax.tick_params(axis="both", labelsize=7, labelbottom=True, labelleft=True)
        ax.grid(alpha=.18, linewidth=.6)
        ax.set_axisbelow(True)

    axes[2, 0].axis("off")
    axes[2, 3].axis("off")
    fig.suptitle("Actual vs predicted asking prices: 10 models", y=.99, fontsize=15)
    fig.text(
        .5, .945,
        "Vehicle features + USD/LKR | Same 4,082 listings from Dataset 2's latest 20% of listing dates | "
        "Plot range: LKR 0–30m (values above capped) | Dashed line: perfect prediction",
        ha="center", fontsize=9,
    )
    fig.subplots_adjust(left=.07, right=.99, bottom=.08, top=.90,
                        wspace=.20, hspace=.36)
    output_path = FIGURES / "all_models_dataset2_actual_vs_predicted.png"
    fig.savefig(output_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
def diagnostics_plot(importance: pd.DataFrame, vif: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    rows = importance.sort_values("mae_increase_lkr")
    axes[0].barh(rows["feature"], rows["mae_increase_lkr"] / 1e6, color=NAVY)
    axes[0].set(xlabel="Increase in MAE when shuffled (LKR millions)", title="Selected-model permutation importance")
    axes[0].grid(axis="x", alpha=.2)
    axes[1].barh(vif["feature"], vif["vif"], color=TEAL)
    axes[1].axvline(5, color="#555", linestyle="--", linewidth=1, label="Common review guide: 5")
    axes[1].set(xlabel="VIF", title="Numeric-feature collinearity check")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="x", alpha=.2)

    fig.tight_layout()
    fig.savefig(FIGURES / "selected_model_feature_diagnostics.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def correlation_heatmap(correlations: pd.DataFrame) -> None:
    matrix = correlations.pivot(
        index="feature", columns="other_feature", values="correlation"
    )
    labels = {
        "vehicle_age_years": "Vehicle age (years)",
        "engine_cc": "Engine capacity (cc)",
        "mileage_km": "Mileage (km)",
        "usd_lkr_monthly_average": "USD/LKR rate",
    }
    matrix = matrix.rename(index=labels, columns=labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(matrix.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(matrix.columns)), labels=matrix.columns,
                  rotation=30, ha="right", rotation_mode="anchor")
    ax.set_yticks(np.arange(len(matrix.index)), labels=matrix.index)
    ax.set_title("Numeric-feature correlations (Pearson)\nDevelopment training pool")
    for row in range(len(matrix.index)):
        for column in range(len(matrix.columns)):
            value = matrix.iat[row, column]
            ax.text(column, row, f"{value:.2f}", ha="center", va="center",
                    fontsize=10, color="white" if abs(value) > .55 else "#243746")
    fig.colorbar(image, ax=ax, fraction=.046, pad=.04, label="Correlation")
    fig.tight_layout()
    fig.savefig(FIGURES / "numeric_feature_correlation_heatmap.png", dpi=240,
                bbox_inches="tight")
    plt.close(fig)


def anomaly_plot(summary: pd.DataFrame) -> None:
    summary = summary.copy()
    summary["short"] = summary["evaluation"].map({
        "Dataset 1 chronological validation": "Dataset 1 validation",
        "Dataset 2 later-period test (latest 20% dates)": "Dataset 2 latest 20% test",
    })
    x = np.arange(len(summary))
    fig, ax = plt.subplots(figsize=(8, 5))
    width = .24
    for i, (column, label, color) in enumerate([
        ("low_price_flags", "Low-price flags", NAVY),
        ("high_price_flags", "High-price flags", COPPER),
        ("unusual_vehicle_profiles", "Unusual vehicle profiles", TEAL),
    ]):
        bars = ax.bar(
            x + (i - 1) * width,
            100 * summary[column] / summary["listings"],
            width,
            label=label,
            color=color,
        )
        label_bar_values(ax, bars, horizontal=False, fmt="{:.1f}%", fontsize=8)
    ax.set_xticks(x, summary["short"])
    ax.set_ylabel("Share of evaluated listings (%)")
    ax.margins(y=.13)
    ax.set_title("Make-model-aware price and vehicle-profile review flags")
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "anomaly_detection_comparison.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def shap_plot(global_values: pd.DataFrame, local_values: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.2]})
    feature_labels = {
        "make_model": "Make/model",
        "vehicle_age_years": "Vehicle age",
        "usd_lkr_monthly_average": "USD/LKR rate",
        "transmission": "Transmission",
        "engine_cc": "Engine capacity",
        "mileage_km": "Mileage",
        "fuel_type": "Fuel type",
        "condition": "Condition",
    }
    global_values = global_values.sort_values("mean_absolute_shap_lkr").tail(10)
    axes[0].barh(
        global_values["feature"].map(lambda value: feature_labels.get(value, value)),
        global_values["mean_absolute_shap_lkr"] / 1e6,
        color=NAVY,
    )
    axes[0].set(xlabel="Mean absolute contribution (LKR millions)", title="Average contribution size")
    axes[0].grid(axis="x", alpha=.2)
    if not local_values.empty:
        case_key = local_values.iloc[0]
        case = local_values.loc[
            local_values["listing_date"].eq(case_key["listing_date"])
            & local_values["make"].eq(case_key["make"])
            & local_values["vehicle_model"].eq(case_key["vehicle_model"])
            & local_values["price_flag"].eq(case_key["price_flag"])
        ].copy()
        case["abs_contribution"] = case["shap_contribution_lkr"].abs()
        case = case.nlargest(8, "abs_contribution").sort_values("shap_contribution_lkr")
        axes[1].barh(
                     case["feature"].map(lambda value: feature_labels.get(value, value)),
                     case["shap_contribution_lkr"] / 1e6,
                     color=[NAVY if x < 0 else COPPER for x in case["shap_contribution_lkr"]])
        axes[1].axvline(0, color="#444", linewidth=.8)
        flag_label = str(case_key["price_flag"]).replace("_", " ")
        suffix = "price flag" if flag_label in {"high", "low"} else flag_label
        background_label = (
            "make-model reference"
            if case_key.get("shap_background_scope") == "make-model"
            else "general reference"
        )
        axes[1].set_title(
            f"Local contributions: {case_key['make']} {case_key['vehicle_model']} "
            f"({suffix}; {background_label})"
        )
        axes[1].set_xlabel("Contribution to estimated price (LKR millions)")
        axes[1].grid(axis="x", alpha=.2)
    fig.suptitle("SHAP explains model estimates, not price-review flags")
    fig.subplots_adjust(wspace=.35, bottom=.14, top=.86)
    fig.savefig(FIGURES / "shap_model_explanations.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def period_means(data: pd.DataFrame) -> None:
    d1_training, d1_validation, _ = split_dataset1(data)
    d2_early, d2_latest, _ = split_dataset2(data)
    periods = [
        ("D1 training", d1_training),
        ("D1 validation", d1_validation),
        ("D2 early", d2_early),
        ("D2 latest test", d2_latest),
    ]
    features = [
        ("vehicle_age_years", "Vehicle age", "Years"),
        ("engine_cc", "Engine capacity", "cc"),
        ("mileage_km", "Mileage", "km"),
        ("price_lkr", "Asking price", "LKR millions"),
        ("usd_lkr_monthly_average", "USD/LKR exchange rate", "LKR per USD"),
    ]
    rows = []
    for column, label, unit in features:
        for name, group in periods:
            values = pd.to_numeric(group[column], errors="coerce").dropna()
            rows.append({
                "feature": column,
                "feature_label": label,
                "unit": unit,
                "evaluation_period": name,
                "listing_rows": len(group),
                "non_missing_rows": len(values),
                "mean_value": values.mean(),
            })
    PERIOD_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PERIOD_SUMMARY_PATH, index=False)

    # Read the saved summary back so the figure always reflects the published table.
    summary = pd.read_csv(PERIOD_SUMMARY_PATH)
    period_order = [name for name, _ in periods]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    x_positions = np.arange(len(period_order))
    period_rows = (
        summary[["evaluation_period", "listing_rows"]]
        .drop_duplicates("evaluation_period")
        .set_index("evaluation_period")["listing_rows"]
    )
    tick_labels = [
        f"{name}\n(n={int(period_rows[name]):,})" for name in period_order
    ]
    line_color = "#315E82"
    for ax, (column, title, unit) in zip(axes.flat, features):
        feature_rows = summary.loc[summary["feature"].eq(column)].set_index(
            "evaluation_period"
        )
        means = feature_rows.loc[period_order, "mean_value"].to_numpy()
        divisor = 1e6 if unit == "LKR millions" else 1
        means = np.asarray(means) / divisor
        ax.plot(x_positions, means, marker="o", markersize=6,
                linewidth=2.4, color=line_color, zorder=3)
        ax.set_xticks(x_positions, tick_labels, fontsize=8)
        ax.set_xlim(-.25, len(periods) - .75)
        ax.set_title(title, fontsize=11, pad=8)
        ax.set_ylabel(unit, fontsize=9)
        ax.set_ylim(bottom=0, top=float(np.nanmax(means)) * 1.18)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    axes.flat[-1].axis("off")
    fig.suptitle("Mean numeric feature levels across evaluation splits", y=.965, fontsize=15)
    fig.text(.5, .025, "Lines connect split means for comparison; Dataset 1 and Dataset 2 cover separate, non-contiguous periods.", ha="center", fontsize=9)
    fig.subplots_adjust(hspace=.42, wspace=.32, bottom=.14, top=.86)
    fig.savefig(FIGURES / "dataset_period_distribution_comparison.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    evaluation_results = pd.read_csv(EVALUATION_PATH)
    make_model_strategy_plot(evaluation_results)
    model_metrics_grid(evaluation_results)
    mae_evaluation_pattern_plot(evaluation_results)
    if TUNING_PATH.exists():
        hyperparameter_tuning_plot(pd.read_csv(TUNING_PATH))
    all_models_prediction_grid(pd.read_csv(ALL_MODEL_PREDICTIONS_PATH))
    diagnostics_plot(pd.read_csv(IMPORTANCE_PATH), pd.read_csv(VIF_PATH))
    correlation_heatmap(pd.read_csv(CORRELATION_PATH))
    anomaly_plot(pd.read_csv(ANOMALY_PATH))
    shap_plot(pd.read_csv(GLOBAL_SHAP_PATH), pd.read_csv(LOCAL_SHAP_PATH))
    data = add_make_model(pd.read_csv(DATA_PATH, parse_dates=["listing_date"]))
    data["listing_date"] = pd.to_datetime(data["listing_date"], utc=True)
    period_means(data)
    print(f"Saved report-ready figures under {FIGURES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
