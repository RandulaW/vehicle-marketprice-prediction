"""Run the notebook and research scripts in project order."""

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = ROOT / "notebooks" / "data_cleaning_&_EDA.ipynb"
OUTPUT_NOTEBOOK_DIR = ROOT / "outputs" / "notebooks"
OUTPUT_DIRS = [
    OUTPUT_NOTEBOOK_DIR,
    ROOT / "outputs" / "results",
    ROOT / "outputs" / "results" / "model_evaluation",
    ROOT / "outputs" / "models",
    ROOT / "outputs" / "results" / "feature_diagnostics",
    ROOT / "outputs" / "results" / "anomaly_detection",
    ROOT / "outputs" / "results" / "shap",
    ROOT / "outputs" / "figures",
]
RAW_DATA_FILES = [
    ROOT / "data" / "raw" / "vehicles.csv",
    ROOT / "data" / "raw" / "car_price_dataset.csv",
]


def run_step(label: str, command: list[str]) -> None:
    """Run one project step and show its progress in the terminal."""
    print(f"\n--- {label} ---", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    missing_files = [path for path in RAW_DATA_FILES if not path.is_file()]
    if missing_files:
        print("Copy these source files into data/raw/ before running:")
        for path in missing_files:
            print(f"- {path.relative_to(ROOT)}")
        raise SystemExit(1)

    # Output folders are ignored by Git, so create them on a fresh clone.
    for output_dir in OUTPUT_DIRS:
        output_dir.mkdir(parents=True, exist_ok=True)

    run_step(
        "Clean data and run EDA notebook",
        [
            sys.executable,
            "-m",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--ExecutePreprocessor.timeout=-1",
            "--output",
            "data_cleaning_&_EDA_executed.ipynb",
            "--output-dir",
            str(OUTPUT_NOTEBOOK_DIR),
            str(NOTEBOOK_PATH),
        ],
    )

    steps = [
        ("Check cleaned datasets", "src.data_preparation.cleaned_datasets_compatibility"),
        ("Prepare market context", "src.data_preparation.prepare_market_context"),
        ("Prepare vehicle modelling data", "src.data_preparation.prepare_model_data"),
        ("Join market context", "src.data_preparation.integrate_market_context"),
        ("Evaluate models on shared chronological splits", "src.modeling.final_model_evaluation"),
        ("Compare tree-model settings with forward CV", "src.modeling.tune_selected_models"),
        ("Analyze feature importance and collinearity", "src.diagnostics.analyze_model_features"),
        ("Detect price anomalies", "src.diagnostics.analyze_price_anomalies"),
        ("Prepare SHAP explanations", "src.diagnostics.explain_model_predictions"),
        ("Create result plots", "src.visualization.plot_model_results"),
    ]

    for label, module in steps:
        run_step(label, [sys.executable, "-m", module])

    print("\nProject run completed.", flush=True)
    print("Executed notebook: outputs/notebooks/data_cleaning_&_EDA_executed.ipynb")
    print("Results: outputs/results/ (grouped by type); figures: outputs/figures/")
    print("Optional CLI demo: python -m src.apps.sample_vehicle_check")
    print("Vehicle UI: python -m streamlit run src/apps/vehicle_check_app.py")
if __name__ == "__main__":
    main()
