"""Two-step Streamlit interface for the vehicle price-review demonstration."""

import streamlit as st

from src.apps.vehicle_check_service import (
    build_vehicle,
    evaluate_vehicle,
    listing_month_coverage_note,
    load_components,
)


st.set_page_config(
    page_title="Vehicle Price Review",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] .main .block-container {
        max-width: 1440px;
        padding-top: 0.45rem;
        padding-bottom: 0.15rem;
    }
    [data-testid="stHeader"] { height: 2rem; }
    [data-testid="stVerticalBlock"] { gap: 0.45rem; }
    [data-testid="stHeaderActionElements"], h1 a, h2 a, h3 a {
        display: none !important;
    }
    h1 {
        font-size: 1.8rem !important;
        padding-bottom: 0 !important;
        margin-bottom: 0.7rem !important;
    }
    h2, h3 { font-size: 1.2rem !important; padding-bottom: 0 !important; }
    .section-title {
        font-size: 1.2rem;
        font-weight: 700;
        line-height: 1.3;
        margin: 1.8rem 0 0.35rem 0;
    }
    .section-title.spaced { margin-bottom: 0.8rem; }
    .listing-context {
        font-size: 1.05rem;
        line-height: 1.5;
        font-weight: 550;
        margin: 0.1rem 0 1.4rem 0;
    }
    .price-card {
        background: var(--secondary-background-color);
        color: var(--text-color);
        border: 1px solid #d8e0e9;
        border-radius: 0.55rem;
        min-height: 5.3rem;
        padding: 0.65rem 0.85rem;
        box-sizing: border-box;
    }
    .price-label {
        color: var(--text-color);
        opacity: 0.75;
        font-size: 0.85rem;
        margin-bottom: 0.25rem;
    }
    .price-value-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        min-height: 2rem;
    }
    .price-value {
        color: var(--text-color);
        font-size: 1.3rem;
        font-weight: 600;
        white-space: nowrap;
    }
    .price-delta {
        display: inline-block;
        border-radius: 1rem;
        padding: 0.3rem 0.65rem;
        font-size: 0.9rem;
        font-weight: 600;
        white-space: nowrap;
    }
    .price-delta.below { background: rgba(205, 89, 82, 0.16); color: #d97972; }
    .price-delta.above { background: rgba(206, 145, 53, 0.17); color: #d8a34f; }
    [data-testid="stForm"] {
        border: 1px solid #d8e0e9;
        border-radius: 0.7rem;
        padding: 0.8rem 1rem 0.55rem 1rem;
        margin-top: 1.15rem;
    }
    [data-testid="stFormSubmitButton"] button { min-height: 2.6rem; }
    [data-testid="stTable"] { border: 1px solid var(--secondary-background-color); }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the selected model and review components…")
def components():
    return load_components()


if "vehicle_check_page" not in st.session_state:
    st.session_state.vehicle_check_page = "input"

try:
    fitted = components()
except (FileNotFoundError, IndexError, ValueError) as error:
    st.error("Project outputs are missing or incomplete. Run `python run_project.py` first.")
    st.caption(str(error))
    st.stop()


def show_input_page() -> None:
    restore_values = st.session_state.pop("vehicle_check_restore_inputs", None)
    if restore_values:
        for key, value in restore_values.items():
            st.session_state[key] = value

    st.caption("STEP 1 OF 2  ·  LISTING DETAILS")
    st.title("Sri Lankan Used-Vehicle Price Review")

    months = fitted["market"]["listing_month"].astype(str).tolist()
    if not months:
        st.error("No monthly exchange-rate context is available. Run the project workflow again.")
        return
    latest_observed_month = fitted.get("latest_vehicle_month")
    default_month_index = (
        months.index(latest_observed_month)
        if latest_observed_month in months
        else 0
    )
    if st.session_state.get("listing_month") not in months:
        st.session_state["listing_month"] = months[default_month_index]
    initial_month = st.session_state["listing_month"]
    initial_year_limit = int(initial_month[:4])
    st.session_state.setdefault(
        "manufacturing_year", min(2018, max(1950, initial_year_limit - 5))
    )
    for key, value in {
        "engine_cc": 1500,
        "mileage_km": 52000,
        "make": "toyota",
        "model": "aqua",
        "transmission": "automatic",
        "fuel_type": "hybrid",
        "condition": "used",
        "asking_price": 6900000,
    }.items():
        st.session_state.setdefault(key, value)

    with st.form("vehicle_check", enter_to_submit=False):
        first, second, third = st.columns(3)
        listing_month = first.selectbox(
            "Listing month", months, key="listing_month"
        )
        year_limit = int(listing_month[:4])
        default_year = min(2018, max(1950, year_limit - 5))
        if (
            "manufacturing_year" in st.session_state
            and st.session_state.manufacturing_year > year_limit
        ):
            st.session_state.manufacturing_year = default_year
        year = second.number_input(
            "Manufacturing year",
            min_value=1950,
            max_value=year_limit,
            step=1,
            key="manufacturing_year",
        )
        engine = third.number_input(
            "Engine capacity (cc)", min_value=1, step=100, key="engine_cc"
        )

        first, second, third = st.columns(3)
        mileage = first.number_input(
            "Mileage (km)", min_value=0, step=1000, key="mileage_km"
        )
        make = second.text_input(
            "Make", key="make", help="For example: Toyota, Suzuki or Honda."
        )
        model = third.text_input(
            "Model", key="model", help="For example: Aqua, Vitz or Alto."
        )

        first, second, third = st.columns(3)
        transmission = first.selectbox(
            "Transmission",
            ["automatic", "manual", "tiptronic", "other transmission"],
            key="transmission",
        )
        fuel = second.selectbox(
            "Fuel type",
            ["petrol", "diesel", "hybrid", "electric", "other fuel type"],
            key="fuel_type",
        )
        condition = third.selectbox(
            "Condition", ["used", "reconditioned", "new"], key="condition"
        )

        first, _, _ = st.columns(3)
        asking = first.number_input(
            "Asking price (LKR)", min_value=1, step=100000, key="asking_price"
        )
        submitted = st.form_submit_button(
            "Check this listing", type="primary", width="stretch"
        )

    st.caption(
        "Price and vehicle-profile results are review signals. They are not proof that a "
        "listing is incorrect or unfair."
    )

    if submitted:
        try:
            vehicle = build_vehicle(
                fitted,
                listing_month,
                int(year),
                engine,
                mileage,
                make,
                model,
                transmission,
                fuel,
                condition,
            )
            result = evaluate_vehicle(fitted, vehicle, asking)
        except ValueError as error:
            st.error(str(error))
            return

        st.session_state.vehicle_check_result = {
            "vehicle": vehicle,
            "result": result,
            "listing_month": listing_month,
            "asking_price": asking,
            "coverage_note": listing_month_coverage_note(fitted, listing_month),
        }
        st.session_state.vehicle_check_restore_inputs = {
            "listing_month": listing_month,
            "manufacturing_year": int(year),
            "engine_cc": engine,
            "mileage_km": mileage,
            "make": make,
            "model": model,
            "transmission": transmission,
            "fuel_type": fuel,
            "condition": condition,
            "asking_price": asking,
        }
        st.session_state.vehicle_check_page = "results"
        st.rerun()


def show_results_page() -> None:
    payload = st.session_state.get("vehicle_check_result")
    if payload is None:
        st.session_state.vehicle_check_page = "input"
        st.rerun()

    top_left, top_right = st.columns([5, 1])
    with top_left:
        st.title("Listing review")
    with top_right:
        if st.button("← Edit listing", width="stretch"):
            st.session_state.vehicle_check_page = "input"
            st.rerun()

    result = payload["result"]
    vehicle = payload["vehicle"]
    month = payload["listing_month"]
    asking = payload["asking_price"]
    pair_label = (
        f"{vehicle.iloc[0]['make'].title()} {vehicle.iloc[0]['model'].title()}"
    )

    st.markdown(
        f'<div class="listing-context">{vehicle.iloc[0]["make"].title()} '
        f'{vehicle.iloc[0]["model"].title()} &nbsp;·&nbsp; '
        f'{int(vehicle.iloc[0]["vehicle_age_years"])} years old &nbsp;·&nbsp; '
        f'{vehicle.iloc[0]["mileage_km"]:,.0f} km &nbsp;·&nbsp; Listed {month}</div>',
        unsafe_allow_html=True,
    )
    estimate_col, asking_col = st.columns(2)
    with estimate_col:
        st.markdown(
            f'<div class="price-card"><div class="price-label">Estimated price</div>'
            f'<div class="price-value">LKR {result["estimate_lkr"]:,.0f}</div></div>',
            unsafe_allow_html=True,
        )
    delta = result["relative_deviation"]
    delta_class = "below" if delta < 0 else "above"
    delta_arrow = "↓" if delta < 0 else "↑"
    with asking_col:
        st.markdown(
            f'<div class="price-card"><div class="price-label">Asking price</div>'
            f'<div class="price-value-row"><span class="price-value">'
            f'LKR {asking:,.0f}</span><span class="price-delta {delta_class}">'
            f'{delta_arrow} {abs(delta):.1%} vs. estimate</span></div></div>',
            unsafe_allow_html=True,
        )

    review_col, explanation_col, contributions_col = st.columns(
        [1.0, 1.05, 1.25], gap="medium"
    )
    with review_col:
        st.markdown(
            '<div class="section-title spaced">Price review</div>',
            unsafe_allow_html=True,
        )
        if result["price_flag"] == "within cutoffs":
            st.success("The asking price is within the review range.")
        elif result["price_flag"] == "high":
            st.warning("The asking price is above the review range.")
        else:
            st.warning("The asking price is below the review range.")

        profile_basis = (
            f"similar {pair_label} listings"
            if result["profile_scope"] == "make-model"
            else "vehicle listings across all models, because there are too few matching listings"
        )
        if result["unusual_vehicle_profile"]:
            st.warning(
                f"The age, engine size and mileage profile is unusual compared with {profile_basis}."
            )
        else:
            st.info(f"No unusual age, engine size or mileage pattern was found among {profile_basis}.")

        st.markdown("**Price review range:**")
        st.write(
            f"A review is prompted below **{abs(result['low_cutoff']):.1%} under** "
            f"or above **{result['high_cutoff']:.1%} over** the estimate."
        )
        if payload["coverage_note"]:
            st.info("No vehicle listings from this month were available in the project data.")
        if result["price_threshold_scope"] == "make-model":
            st.caption(
                f"This range is based on past {pair_label} listings; use it as a guide for manual review."
            )
        else:
            st.caption(
                f"This range uses past listings across vehicle types because there are too few "
                f"{pair_label} examples; use it as a guide for manual review."
            )

    with explanation_col:
        st.markdown(
            '<div class="section-title">What influenced the estimate</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"**Starting estimate for comparison: LKR {result['reference_prediction_lkr']:,.0f}**"
        )
        st.caption(result["shap_reference_description"])
        st.write(result["shap_summary"])

    with contributions_col:
        st.markdown(
            '<div class="section-title spaced">Details affecting the estimate</div>',
            unsafe_allow_html=True,
        )
        rows = [
            {
                "Feature": (
                    "Engine CC" if name == "engine_cc"
                    else name.replace("_", " ").title()
                ),
                "Contribution (LKR)": f"{value:+,.0f}",
            }
            for name, value in result["shap_contributions"]
        ]
        if rows:
            st.table(rows)
        else:
            st.caption("No nonzero feature contributions were produced for this estimate.")
        st.caption(
            "Compared with the starting estimate, positive amounts raise this estimate and "
            "negative amounts lower it. Listed from largest effect to smallest."
        )
        st.caption("These details explain the estimate, not whether the asking price is fair.")


if st.session_state.vehicle_check_page == "results":
    show_results_page()
else:
    show_input_page()
