"""Interactive view of the project's saved analysis and evaluation results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
RESULT_DIR = ROOT / "outputs" / "results"
FIGURE_DIR = ROOT / "outputs" / "figures"


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    """Load a saved project table once per dashboard session."""
    return pd.read_csv(path, low_memory=False)


def read_table(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    return load_csv(str(path))


def show_figure(name: str, caption: str) -> None:
    path = FIGURE_DIR / name
    if path.is_file():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"Run `python run_project.py` to create {name}.")


def million_format(values: pd.Series) -> pd.Series:
    return (values / 1_000_000).round(3)


def show_overview(data: pd.DataFrame) -> None:
    st.subheader("Project overview")
    st.write(
        "The project estimates used-car asking prices, flags unusually high or "
        "low prices for review, and explains model predictions. A flag is not "
        "proof of fraud or an incorrect listing."
    )
    counts = data["dataset"].value_counts()
    dataset_1 = int(counts.get("dataset_1", 0))
    dataset_2 = int(counts.get("dataset_2", 0))
    col1, col2, col3 = st.columns(3)
    col1.metric("Cleaned listings", f"{len(data):,}")
    col2.metric("Dataset 1 listings", f"{dataset_1:,}")
    col3.metric("Dataset 2 listings", f"{dataset_2:,}")
    st.info(
        "The source datasets cover separate periods. Dataset 2 prices use the "
        "project's working conversion of `price_original × 100,000`; the "
        "publisher has not independently confirmed that unit."
    )


def show_eda(data: pd.DataFrame) -> None:
    st.subheader("Data and exploratory analysis")
    dataset_names = {
        "dataset_1": "Dataset 1 · 2022–2023",
        "dataset_2": "Dataset 2 · 2024–2025",
    }
    selected = st.selectbox(
        "Dataset", list(dataset_names), format_func=lambda key: dataset_names[key]
    )
    frame = data.loc[data["dataset"] == selected].copy()
    frame["listing_date"] = pd.to_datetime(
        frame["listing_date"], errors="coerce", utc=True
    )
    frame = frame.loc[frame["price_lkr"].gt(0)].copy()

    dates = frame["listing_date"].dropna()
    date_span = "Unavailable"
    if not dates.empty:
        date_span = f"{dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}"
    metrics = st.columns(3)
    metrics[0].metric("Listings", f"{len(frame):,}")
    metrics[1].metric("Median asking price", f"LKR {frame['price_lkr'].median():,.0f}")
    metrics[2].metric("Listing period", date_span)

    left, right = st.columns(2)
    with left:
        st.markdown("**Asking-price distribution**")
        values = frame["price_lkr"].dropna().to_numpy()
        fig, ax = plt.subplots(figsize=(7, 4))
        bins = np.geomspace(max(values.min(), 1), values.max(), 45)
        ax.hist(values, bins=bins, color="#3b6ea8", edgecolor="white")
        ax.set_xscale("log")
        ax.set_xlabel("Asking price (LKR, log scale)")
        ax.set_ylabel("Listings")
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.markdown("**Listings by month**")
        monthly = (
            frame.dropna(subset=["listing_date"])
            .assign(
                month=lambda rows: rows["listing_date"]
                .dt.tz_convert(None)
                .dt.to_period("M")
                .astype(str)
            )
            .groupby("month").size()
        )
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(monthly.index, monthly.values, color="#3b6ea8")
        ax.set_ylabel("Listings")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    numeric_choices = [
        ("vehicle_age_years", "Vehicle age (years)"),
        ("mileage_km", "Mileage (km)"),
        ("engine_cc", "Engine capacity (cc)"),
    ]
    available = [(col, label) for col, label in numeric_choices if col in frame]
    x_col, x_label = st.selectbox(
        "Compare asking price with",
        available,
        format_func=lambda item: item[1],
    )
    scatter = frame[[x_col, "price_lkr"]].dropna()
    if len(scatter) > 4_000:
        scatter = scatter.sample(4_000, random_state=42)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.scatter(scatter[x_col], scatter["price_lkr"], s=12, alpha=0.25, color="#3b6ea8")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Asking price (LKR)")
    ax.set_yscale("log")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Scatter uses up to 4,000 randomly sampled listings; price uses a log scale.")

    categorical_choices = [
        (column, label)
        for column, label in [
            ("make", "Make"),
            ("model", "Model"),
            ("transmission", "Transmission"),
            ("fuel_type", "Fuel type"),
            ("condition", "Condition"),
        ]
        if column in frame
    ]
    category_column, category_label = st.selectbox(
        "Category distribution",
        categorical_choices,
        format_func=lambda item: item[1],
    )
    category_counts = (
        frame[category_column]
        .fillna("Missing")
        .astype(str)
        .value_counts()
        .head(15)
        .sort_values()
    )
    fig, ax = plt.subplots(figsize=(10, max(3, 0.3 * len(category_counts))))
    ax.barh(category_counts.index, category_counts.values, color="#3b6ea8")
    ax.set_xlabel("Listings")
    ax.set_ylabel(category_label)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    corr_columns = ["vehicle_age_years", "engine_cc", "mileage_km", "price_lkr"]
    corr_columns = [column for column in corr_columns if column in frame]
    correlation = frame[corr_columns].corr(method="spearman")
    missing = frame[
        [column for column in corr_columns if column in frame]
        + [column for column in ["make", "model", "transmission", "fuel_type", "condition"] if column in frame]
    ].isna().sum().to_frame("missing listings")
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("**Spearman correlations**")
        fig, ax = plt.subplots(figsize=(6, 4))
        image = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(correlation.columns)), correlation.columns, rotation=35, ha="right")
        ax.set_yticks(range(len(correlation.index)), correlation.index)
        for i in range(len(correlation.index)):
            for j in range(len(correlation.columns)):
                ax.text(j, i, f"{correlation.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
        fig.colorbar(image, ax=ax, label="Spearman correlation")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.markdown("**Missing values after cleaning**")
        st.dataframe(missing, width="stretch")


def show_market_context(context: pd.DataFrame | None) -> None:
    st.subheader("Market context")
    if context is None:
        st.warning("Market context data are missing. Run the project workflow first.")
        return
    context = context.copy()
    context["month_date"] = pd.to_datetime(context["listing_month"], errors="coerce")
    context = context.sort_values("month_date")
    st.caption(
        "Context coverage is broader than the listing periods. Gaps in the "
        "exchange-rate plot are intentional; the two listing datasets are not "
        "a continuous time series."
    )
    fig, ax = plt.subplots(figsize=(11, 4))
    dates = context["month_date"]
    segments = dates.diff().dt.days.gt(45).cumsum()
    for _, segment in context.groupby(segments):
        ax.plot(
            segment["month_date"],
            segment["usd_lkr_monthly_average"],
            marker="o",
            linewidth=1.5,
            color="#3b6ea8",
        )
    ax.set_ylabel("Monthly average USD/LKR")
    ax.set_xlabel("Month")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    table = context[[
        "listing_month", "usd_lkr_monthly_average", "dmt_car_transfers",
        "import_policy_environment",
    ]].copy()
    table = table.rename(columns={
        "listing_month": "Month",
        "usd_lkr_monthly_average": "USD/LKR average",
        "dmt_car_transfers": "DMT transfers (cars)",
        "import_policy_environment": "Policy period",
    })
    st.dataframe(table, width="stretch", hide_index=True)
    st.caption(
        "DMT transfer counts are shown for context but excluded from model "
        "features because December 2024 is missing."
    )


def show_model_results(results: pd.DataFrame) -> None:
    st.subheader("Model evaluation")
    st.caption(
        "Choose an evaluation to inspect its saved metrics. The mixed-period "
        "random split is secondary; the chronological validation and later-period "
        "test are more relevant to time-based generalization."
    )
    if results.empty:
        st.warning("Model evaluation results are missing. Run the project workflow first.")
        return

    comparison_tab, cv_tab, tuning_tab, prediction_tab = st.tabs([
        "Model comparison", "Cross-validation", "Tuning", "Prediction diagnostics"
    ])
    with comparison_tab:
        show_figure(
            "model_performance_comparison.png",
            "Held-out model comparisons; this plot does not show CV or tuning.",
        )
    with cv_tab:
        show_figure(
            "model_cross_validation_comparison.png",
            "Cross-validation means and fold variation.",
        )
    with tuning_tab:
        show_figure(
            "selected_model_tuning_comparison.png",
            "Forward-chaining CV comparison of the tested tuning settings.",
        )
    with prediction_tab:
        left, right = st.columns(2)
        with left:
            show_figure(
                "dataset1_validation_actual_vs_predicted.png",
                "Dataset 1 chronological validation: actual and predicted prices.",
            )
        with right:
            show_figure(
                "dataset2_test_actual_vs_predicted.png",
                "Dataset 2 later-period test: actual and predicted prices.",
            )

    groups = results["result_group"].dropna().unique().tolist()
    selected_group = st.selectbox("Result set", groups)
    group_rows = results.loc[results["result_group"] == selected_group]
    evaluations = group_rows["evaluation"].dropna().unique().tolist()
    selected_evaluation = st.selectbox("Evaluation", evaluations)
    selected = group_rows.loc[group_rows["evaluation"] == selected_evaluation].copy()
    selected["model_label"] = selected["model"].astype(str)
    has_setting = selected["setting"].notna()
    selected.loc[has_setting, "model_label"] += " · " + selected.loc[has_setting, "setting"].astype(str)
    display = selected[[
        "model_label", "configuration", "cv_folds", "mae_lkr", "rmse_lkr", "r2", "mae_rank"
    ]].rename(columns={
        "model_label": "Model / setting",
        "configuration": "Features",
        "cv_folds": "CV folds",
        "mae_lkr": "MAE (LKR)",
        "rmse_lkr": "RMSE (LKR)",
        "r2": "R²",
        "mae_rank": "MAE rank",
    })
    st.dataframe(
        display.style.format({"MAE (LKR)": "{:,.0f}", "RMSE (LKR)": "{:,.0f}", "R²": "{:.3f}"}),
        width="stretch",
        hide_index=True,
    )
    chart = selected.copy()
    chart["MAE (LKR millions)"] = chart["mae_lkr"] / 1_000_000
    chart = chart.sort_values("MAE (LKR millions)")
    fig, ax = plt.subplots(figsize=(10, max(3, 0.35 * len(chart))))
    colors = chart["configuration"].map({
        "A: vehicle-only": "#3b6ea8",
        "B: vehicle + market context": "#e58b32",
        "Feature-free median": "#8a8a8a",
    }).fillna("#3b6ea8")
    ax.barh(chart["model_label"], chart["MAE (LKR millions)"], color=colors)
    ax.set_xlabel("MAE (LKR millions)")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def show_diagnostics(
    permutation: pd.DataFrame | None,
    vif: pd.DataFrame | None,
) -> None:
    st.subheader("Feature diagnostics")
    show_figure(
        "feature_diagnostics.png",
        "Permutation importance and numeric feature collinearity diagnostics.",
    )
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Permutation importance**")
        if permutation is not None:
            st.dataframe(permutation, width="stretch", hide_index=True)
        else:
            st.info("Permutation-importance results are not available.")
    with col2:
        st.markdown("**Variance inflation factors**")
        if vif is not None:
            st.dataframe(vif, width="stretch", hide_index=True)
        else:
            st.info("VIF results are not available.")
    st.caption(
        "Permutation importance describes reliance in the evaluated model; "
        "it is not causal evidence. VIF checks numeric feature collinearity."
    )


def show_anomalies(summary: pd.DataFrame, candidates: pd.DataFrame) -> None:
    st.subheader("Anomaly review signals")
    st.caption(
        "Price flags use calibrated prediction residuals. LOF flags unusual "
        "vehicle profiles without using price. Neither signal confirms fraud."
    )
    if summary.empty:
        st.warning("Anomaly summaries are missing. Run the project workflow first.")
        return
    st.dataframe(summary, width="stretch", hide_index=True)
    if candidates.empty:
        return
    col1, col2, col3 = st.columns(3)
    evaluation = col1.selectbox("Evaluation period", candidates["evaluation"].unique())
    model = col2.selectbox(
        "Anomaly model",
        candidates.loc[candidates["evaluation"] == evaluation, "prediction_model"].unique(),
    )
    signal = col3.selectbox(
        "Signal",
        ["Any price flag", "High-price flag", "Low-price flag", "LOF profile flag", "Price and LOF overlap"],
    )
    subset = candidates.loc[
        (candidates["evaluation"] == evaluation)
        & (candidates["prediction_model"] == model)
    ].copy()
    signal_columns = {
        "Any price flag": "any_price_flag",
        "High-price flag": "high_price_flag",
        "Low-price flag": "low_price_flag",
        "LOF profile flag": "lof_vehicle_flag",
        "Price and LOF overlap": "price_and_vehicle_overlap",
    }
    subset = subset.loc[subset[signal_columns[signal]].astype(bool)]
    subset["absolute_deviation"] = subset["relative_deviation"].abs()
    subset = subset.sort_values("absolute_deviation", ascending=False)
    st.write(f"Flagged listings in this view: **{len(subset):,}**")
    columns = [
        "listing_date", "dataset", "make", "vehicle_model", "year", "engine_cc",
        "mileage_km", "price_lkr", "predicted_lkr", "relative_deviation",
        "low_price_flag", "high_price_flag", "lof_vehicle_flag",
    ]
    st.dataframe(
        subset[[column for column in columns if column in subset]].head(100),
        width="stretch",
        hide_index=True,
    )
    st.caption("Showing up to 100 listings, ordered by absolute relative price deviation.")
    show_figure(
        "anomaly_detection_comparison.png",
        "Counts of low/high price flags and unusual vehicle profiles.",
    )


def show_shap(global_shap: pd.DataFrame | None, local_shap: pd.DataFrame | None) -> None:
    st.subheader("SHAP explanations")
    st.caption(
        "SHAP contributions explain the model's predicted price relative to its "
        "reference prediction. They do not directly explain the residual or prove why a price was flagged."
    )
    show_figure("shap_model_explanations.png", "Global and selected-listing SHAP explanations.")
    if global_shap is not None and not global_shap.empty:
        models = global_shap["prediction_model"].dropna().unique().tolist()
        selected_model = st.selectbox("SHAP model", models)
        importance = global_shap.loc[global_shap["prediction_model"] == selected_model]
        importance = importance.nlargest(10, "mean_absolute_shap_lkr").sort_values("mean_absolute_shap_lkr")
        fig, ax = plt.subplots(figsize=(9, max(3, 0.35 * len(importance))))
        ax.barh(importance["feature"], importance["mean_absolute_shap_lkr"] / 1_000_000, color="#3b6ea8")
        ax.set_xlabel("Mean absolute SHAP contribution (LKR millions)")
        ax.grid(axis="x", alpha=0.2)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    if local_shap is None or local_shap.empty:
        st.info("Selected-listing SHAP explanations are not available.")
        return

    key_columns = [
        "prediction_model", "price_flag", "listing_date", "make", "vehicle_model",
        "year", "actual_lkr", "predicted_lkr", "relative_deviation",
    ]
    listings = local_shap[key_columns].drop_duplicates().reset_index(drop=True)
    listings["choice"] = listings.apply(
        lambda row: (
            f"{row['prediction_model']} · {row['price_flag']} · "
            f"{row['listing_date']} · {row['make']} {row['vehicle_model']} "
            f"({row['year']})"
        ),
        axis=1,
    )
    selected_choice = st.selectbox("Flagged listing example", listings["choice"].tolist())
    listing = listings.loc[listings["choice"] == selected_choice].iloc[0]
    match = pd.Series(True, index=local_shap.index)
    for column in key_columns:
        match &= local_shap[column].eq(listing[column])
    contributions = local_shap.loc[match].sort_values("shap_contribution_lkr")
    metric_cols = st.columns(3)
    metric_cols[0].metric("Asking price", f"LKR {listing['actual_lkr']:,.0f}")
    metric_cols[1].metric("Model estimate", f"LKR {listing['predicted_lkr']:,.0f}")
    metric_cols[2].metric("Asking-price deviation", f"{listing['relative_deviation']:.1%}")
    fig, ax = plt.subplots(figsize=(9, max(3, 0.35 * len(contributions))))
    colors = ["#3b8c6e" if value >= 0 else "#c45a55" for value in contributions["shap_contribution_lkr"]]
    ax.barh(contributions["feature"], contributions["shap_contribution_lkr"] / 1_000_000, color=colors)
    ax.axvline(0, color="#555555", linewidth=0.8)
    ax.set_xlabel("Contribution to predicted price (LKR millions)")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def main() -> None:
    st.set_page_config(page_title="Vehicle Price Research Results", layout="wide")
    st.title("Sri Lankan Used-Car Price Research")
    st.caption("Results dashboard · EDA, model evaluation, anomaly review, and explanations")

    data = read_table(DATA_DIR / "vehicle_market_model_data.csv")
    if data is None:
        st.error("Processed model data are missing. Run `python run_project.py` first.")
        st.stop()
    results = read_table(RESULT_DIR / "model_evaluation" / "prediction_results_summary.csv")
    context = read_table(DATA_DIR / "market_context_monthly.csv")
    anomaly_summary = read_table(RESULT_DIR / "anomaly_detection" / "anomaly_detection_summary.csv")
    candidates = read_table(RESULT_DIR / "anomaly_detection" / "price_anomaly_candidates.csv")
    global_shap = read_table(RESULT_DIR / "shap" / "shap_global_importance.csv")
    local_shap = read_table(RESULT_DIR / "shap" / "shap_local_explanations.csv")
    permutation = read_table(RESULT_DIR / "feature_diagnostics" / "feature_permutation_importance.csv")
    vif = read_table(RESULT_DIR / "feature_diagnostics" / "numeric_feature_vif.csv")

    show_overview(data)
    data_tab, market_tab, model_tab, diagnostics_tab, anomaly_tab, shap_tab = st.tabs([
        "Data & EDA", "Market context", "Model results", "Feature diagnostics", "Anomaly review", "SHAP explanations"
    ])
    with data_tab:
        show_eda(data)
    with market_tab:
        show_market_context(context)
    with model_tab:
        show_model_results(results if results is not None else pd.DataFrame())
    with diagnostics_tab:
        show_diagnostics(permutation, vif)
    with anomaly_tab:
        show_anomalies(
            anomaly_summary if anomaly_summary is not None else pd.DataFrame(),
            candidates if candidates is not None else pd.DataFrame(),
        )
    with shap_tab:
        show_shap(global_shap, local_shap)


if __name__ == "__main__":
    main()
