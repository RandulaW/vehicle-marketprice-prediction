"""Run a sample listing check from the command line."""

from pathlib import Path
import sys

import pandas as pd

# Support both `python -m src.apps.sample_vehicle_check` and direct script runs.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.apps.vehicle_check_service import (
    build_vehicle,
    evaluate_vehicle,
    listing_month_coverage_note,
    load_components,
)


def ask_number(label: str, *, integer: bool = False, minimum: float = 0) -> float:
    while True:
        try:
            value = float(input(f"{label}: ").strip().replace(",", ""))
            if value < minimum or (integer and not value.is_integer()):
                raise ValueError
            return int(value) if integer else value
        except ValueError:
            print("Enter a valid value.")


def ask_category(label: str, training: pd.Series) -> str:
    """Prompt for a category and show common training-set examples."""
    examples = ", ".join(
        training.dropna().astype(str).value_counts().head(5).index.tolist()
    )
    return input(f"{label} (examples: {examples}): ").strip()


def main() -> None:
    components = load_components()
    print("Enter the listing month and vehicle details.")
    available_months = sorted(
        components["market"]["listing_month"].astype(str).unique().tolist()
    )
    while True:
        month = input("Listing month (YYYY-MM): ").strip()
        if month in available_months:
            break
        print(
            f"No saved exchange-rate context for '{month}'. "
            "Choose a month from the available year-months:"
        )
        print(", ".join(available_months))

    vehicle = build_vehicle(
        components,
        month,
        ask_number("Manufacturing year", integer=True, minimum=1900),
        ask_number("Engine capacity (cc)", minimum=1),
        ask_number("Mileage (km)"),
        ask_category("Make", components["data"]["make"]),
        ask_category("Model", components["data"]["model"]),
        ask_category("Transmission", components["data"]["transmission"]),
        ask_category("Fuel type", components["data"]["fuel_type"]),
        ask_category("Condition", components["data"]["condition"]),
    )
    asking = ask_number("Asking price in LKR", minimum=0.01)
    result = evaluate_vehicle(components, vehicle, asking)
    coverage_note = listing_month_coverage_note(components, month)
    relation = "above" if result["relative_deviation"] >= 0 else "below"
    print("\nPrice check")
    if coverage_note:
        print(f"Data coverage note: {coverage_note}")
    print(f"Model estimate: LKR {result['estimate_lkr']:,.0f}")
    print(f"Asking price: LKR {asking:,.0f} ({abs(result['relative_deviation']):.1%} {relation})")
    if result["price_threshold_scope"] == "make-model":
        review_basis = "past listings of this make-model"
    else:
        review_basis = "all vehicle types (few matching make-model listings)"
    print(f"Price review: {result['price_flag']} (range based on {review_basis})")
    print(
        "Relative-deviation cutoffs: "
        f"low {result['low_cutoff']:+.1%} / high {result['high_cutoff']:+.1%}"
    )
    print()
    profile_basis = (
        "similar make-model listings"
        if result["profile_scope"] == "make-model"
        else "all vehicle types (few matching make-model listings)"
    )
    print(
        "Vehicle profile:",
        "unusual pattern flagged" if result["unusual_vehicle_profile"] else "no unusual pattern flagged",
        f"({profile_basis})",
    )
    print(f"Model: {result['model_name']}")
    print(f"\nStarting reference price: LKR {result['reference_prediction_lkr']:,.0f}")
    print(result["shap_reference_description"])
    print(result["shap_summary"])
    if result["shap_contributions"]:
        print("SHAP feature contributions relative to the reference (largest absolute impact first):")
        for feature, amount in result["shap_contributions"]:
            print(f"- {feature.replace('_', ' ').title()}: {amount:+,.0f} LKR")
    else:
        print("No nonzero feature contributions were produced for this estimate.")
    print("\nSHAP contributions explain the model estimate, not the asking-price flag.")


if __name__ == "__main__":
    main()
