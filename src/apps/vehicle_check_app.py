"""Streamlit interface for checking a sample vehicle listing."""

import streamlit as st

from src.apps.vehicle_check_service import (
    build_vehicle,
    evaluate_vehicle,
    listing_month_coverage_note,
    load_components,
)


st.set_page_config(page_title="Vehicle Price Review", page_icon="🚗", layout="centered")
st.title("Sri Lankan Used Vehicle Price Review")
st.caption("Enter a listing to see a model estimate, review signals and prediction explanation.")


@st.cache_resource(show_spinner="Loading the selected model…")
def components():
    return load_components()


try:
    fitted = components()
except (FileNotFoundError, IndexError, ValueError) as error:
    st.error("Project outputs are missing. Run `python run_project.py` first.")
    st.stop()

with st.form("vehicle_check"):
    months = fitted["market"]["listing_month"].astype(str).tolist()
    listing_month = st.selectbox("Listing month", months)
    col1, col2 = st.columns(2)
    year = col1.number_input("Manufacturing year", min_value=1950, max_value=int(listing_month[:4]), value=min(2018, int(listing_month[:4])), step=1)
    engine = col2.number_input("Engine capacity (cc)", min_value=1, value=1500, step=100)
    mileage = col1.number_input("Mileage (km)", min_value=0, value=52000, step=1000)
    make = col2.text_input("Make", "toyota")
    model = col1.text_input("Model", "aqua")
    transmission = col2.selectbox("Transmission", ["automatic", "manual", "tiptronic", "other transmission"])
    fuel = col1.selectbox("Fuel type", ["petrol", "diesel", "hybrid", "electric", "other fuel type"])
    condition = col2.selectbox("Condition", ["used", "reconditioned", "new"])
    asking = st.number_input("Asking price (LKR)", min_value=1, value=6900000, step=100000)
    submitted = st.form_submit_button("Check listing", type="primary")

if submitted:
    try:
        vehicle = build_vehicle(fitted, listing_month, int(year), engine, mileage, make, model, transmission, fuel, condition)
        result = evaluate_vehicle(fitted, vehicle, asking)
    except ValueError as error:
        st.error(str(error))
    else:
        left, right = st.columns(2)
        left.metric("Model estimate", f"LKR {result['estimate_lkr']:,.0f}")
        right.metric("Asking price", f"LKR {asking:,.0f}", f"{result['relative_deviation']:+.1%} vs estimate")
        coverage_note = listing_month_coverage_note(fitted, listing_month)
        if coverage_note:
            st.info(f"Data coverage note: {coverage_note}")
        if result["price_flag"] == "within cutoffs":
            st.success("Price deviation is within the calibrated review cutoffs.")
        else:
            st.warning(f"Price review signal: {result['price_flag']} price deviation.")
        if result["unusual_vehicle_profile"]:
            st.warning("LOF flagged an unusual age, engine-size and mileage profile.")
        else:
            st.info("LOF did not flag an unusual age, engine-size and mileage profile.")
        st.caption(f"Selected model: {result['model_name']} · USD/LKR context for {listing_month}: {vehicle.iloc[0]['usd_lkr_monthly_average']:.1f}")
        st.caption(
            "Price cutoffs are global 2.5th/97.5th percentile limits calibrated from "
            f"{fitted['cutoff_calibration_rows']:,} full-history forward OOF predictions; "
            "they are not make/model-specific."
        )
        st.caption(
            "Relative-deviation limits: "
            f"low {result['low_cutoff']:+.1%} · high {result['high_cutoff']:+.1%}"
        )
        st.subheader("Why the model gave this estimate")
        st.write(f"SHAP reference prediction: **LKR {result['reference_prediction_lkr']:,.0f}**")
        st.caption(result["shap_reference_description"])
        st.write(result["shap_summary"])
        st.dataframe([{"Feature": name.replace("_", " ").title(), "Contribution (LKR)": value} for name, value in result["shap_contributions"]], hide_index=True, width="stretch")
        st.caption("All input-feature contributions relative to the reference prediction, ordered by absolute size. Positive values move the estimate above the reference; negative values move it below.")
        st.caption("SHAP contributions explain the model estimate. They do not explain the price deviation or prove a listing is unfair.")
        st.caption("Review signals are prompts for manual checks, not confirmation of an error or fraud.")
