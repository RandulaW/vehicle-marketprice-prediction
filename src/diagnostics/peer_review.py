"""Shared make-model-conditioned review calibration helpers."""

import pandas as pd

from src.modeling.model_workflow import NUMERIC_FEATURES, fit_lof


GLOBAL_MAKE_MODEL = "__global__"
MIN_PRICE_OOF_ROWS = 200
MIN_PROFILE_ROWS = 100
MIN_SHAP_BACKGROUND_ROWS = 100


def relative_deviation_limits(
    values: pd.Series, low_quantile: float, high_quantile: float
) -> tuple[float, float]:
    values = pd.to_numeric(values, errors="coerce").dropna()
    if values.empty:
        raise ValueError("No out-of-fold deviations are available for calibration.")
    return float(values.quantile(low_quantile)), float(values.quantile(high_quantile))


def make_threshold_rows(
    calibration: pd.DataFrame,
    *,
    evaluation: str,
    purpose: str,
    model: str,
    configuration: str,
    calibration_name: str,
    low_quantile: float,
    high_quantile: float,
    minimum_rows: int = MIN_PRICE_OOF_ROWS,
) -> pd.DataFrame:
    """Return global fallback and supported make-model threshold rows."""
    global_low, global_high = relative_deviation_limits(
        calibration["relative_deviation"], low_quantile, high_quantile
    )
    base = {
        "evaluation": evaluation,
        "purpose": purpose,
        "model": model,
        "configuration": configuration,
        "calibration": calibration_name,
        "low_percentile": 100 * low_quantile,
        "high_percentile": 100 * high_quantile,
        "minimum_pair_oof_rows": minimum_rows,
    }
    rows = [{
        **base,
        "minimum_pair_oof_rows": None,
        "make_model": GLOBAL_MAKE_MODEL,
        "threshold_scope": "global fallback",
        "low_relative_deviation": global_low,
        "high_relative_deviation": global_high,
        "calibration_rows": len(calibration),
    }]
    for pair, group in calibration.groupby("make_model", dropna=False):
        if len(group) < minimum_rows:
            continue
        low, high = relative_deviation_limits(
            group["relative_deviation"], low_quantile, high_quantile
        )
        rows.append({
            **base,
            "make_model": str(pair),
            "threshold_scope": "make-model",
            "low_relative_deviation": low,
            "high_relative_deviation": high,
            "calibration_rows": len(group),
        })
    return pd.DataFrame(rows)


def threshold_for_pair(threshold_rows: pd.DataFrame, make_model: str) -> pd.Series:
    """Choose the pair threshold when available, otherwise its global fallback."""
    pair_rows = threshold_rows.loc[
        threshold_rows["threshold_scope"].eq("make-model")
        & threshold_rows["make_model"].astype(str).eq(str(make_model))
    ]
    if not pair_rows.empty:
        return pair_rows.iloc[0]
    global_rows = threshold_rows.loc[
        threshold_rows["threshold_scope"].eq("global fallback")
    ]
    if global_rows.empty:
        raise ValueError("The threshold table does not contain a global fallback row.")
    return global_rows.iloc[0]


def profile_detector_for_pair(
    training: pd.DataFrame,
    make_model: str,
    cache: dict,
    *,
    minimum_rows: int = MIN_PROFILE_ROWS,
):
    """Return a cached peer LOF model when supported, else the cached global model."""
    key = str(make_model)
    if key in cache:
        return cache[key], "make-model", len(training.loc[training["make_model"].eq(key)])

    peer_rows = training.loc[training["make_model"].eq(key)]
    if len(peer_rows) >= minimum_rows:
        cache[key] = fit_lof(peer_rows)
        return cache[key], "make-model", len(peer_rows)

    if GLOBAL_MAKE_MODEL not in cache:
        cache[GLOBAL_MAKE_MODEL] = fit_lof(training)
    return cache[GLOBAL_MAKE_MODEL], "global fallback", len(peer_rows)


def select_background_rows(
    training: pd.DataFrame,
    make_model: str,
    *,
    size: int,
    random_state: int,
    minimum_rows: int = MIN_SHAP_BACKGROUND_ROWS,
) -> tuple[pd.DataFrame, str]:
    """Select a stable peer background when supported, with global fallback."""
    peers = training.loc[training["make_model"].eq(str(make_model))]
    if len(peers) >= minimum_rows:
        return peers.sample(min(size, len(peers)), random_state=random_state), "make-model"
    return (
        training.sample(min(size, len(training)), random_state=random_state),
        "global fallback",
    )
