"""Shared pricing formula, validation, and model inference helpers.

This module centralizes the ground-truth gold jewellery pricing formula,
karat/weight validation, engineered feature calculation, INR formatting,
and model prediction logic so the notebook, Streamlit app, and test suite
stay completely consistent.
"""

from __future__ import annotations

import os
from typing import Any

import joblib
import numpy as np

BASE_RATE: float = 7000.0  # INR per gram of 24K gold at gold_rate_index = 100
MIN_KARAT: float = 14.0
MAX_KARAT: float = 24.0
DATA_SEED: int = 42

DEFAULT_MODEL_PATH: str = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "models", "gold_model.pkl")
)


def compute_gold_pricing(
    weight_g: float | np.ndarray,
    karat: float | np.ndarray,
    making_pct: float | np.ndarray,
    gold_rate_index: float | np.ndarray,
) -> dict[str, float | np.ndarray]:
    """Compute ground-truth gold jewellery pricing components using NumPy.

    Parameters
    ----------
    weight_g : float or np.ndarray
        Gross weight of the gold piece in grams.
    karat : float or np.ndarray
        Gold purity in karats (valid retail range: 14 to 24).
    making_pct : float or np.ndarray
        Making charge percentage applied on the metal value.
    gold_rate_index : float or np.ndarray
        Daily gold rate index (100 corresponds to BASE_RATE = 7000 INR/g for 24K).

    Returns
    -------
    dict[str, float | np.ndarray]
        Dictionary containing ``rate_per_gram``, ``pure_gold_g``,
        ``metal_value``, ``making_amount``, and ``final_price``.
    """
    is_scalar = np.ndim(weight_g) == 0 and np.ndim(karat) == 0 and np.ndim(making_pct) == 0 and np.ndim(gold_rate_index) == 0

    w = np.asarray(weight_g, dtype=np.float64)
    k = np.asarray(karat, dtype=np.float64)
    m = np.asarray(making_pct, dtype=np.float64)
    idx = np.asarray(gold_rate_index, dtype=np.float64)

    rate_per_gram = BASE_RATE * idx / 100.0
    pure_gold_g = w * (k / 24.0)
    metal_value = pure_gold_g * rate_per_gram
    making_amount = metal_value * m / 100.0
    final_price = metal_value + making_amount

    if is_scalar:
        return {
            "rate_per_gram": float(rate_per_gram),
            "pure_gold_g": float(pure_gold_g),
            "metal_value": float(metal_value),
            "making_amount": float(making_amount),
            "final_price": float(final_price),
        }

    return {
        "rate_per_gram": rate_per_gram,
        "pure_gold_g": pure_gold_g,
        "metal_value": metal_value,
        "making_amount": making_amount,
        "final_price": final_price,
    }


def validate_karat(karat: float) -> tuple[bool, str]:
    """Validate that gold purity in karats is within the supported 14K to 24K range."""
    if karat < MIN_KARAT or karat > MAX_KARAT:
        return False, "Karat must be between 14 and 24"
    return True, "Valid karat"


def validate_inputs(weight_g: float, karat: float) -> tuple[bool, str]:
    """Validate jewellery piece weight and karat before running estimation."""
    if weight_g <= 0:
        return False, "Weight must be greater than 0 grams"
    return validate_karat(karat)


def build_engineered_features(
    weight_g: float | np.ndarray,
    karat: float | np.ndarray,
    making_pct: float | np.ndarray,
    gold_rate_index: float | np.ndarray,
) -> np.ndarray:
    """Construct the 2D feature matrix [metal_value, making_amount] using NumPy."""
    pricing = compute_gold_pricing(weight_g, karat, making_pct, gold_rate_index)
    metal_value = np.asarray(pricing["metal_value"], dtype=np.float64).ravel()
    making_amount = np.asarray(pricing["making_amount"], dtype=np.float64).ravel()
    return np.column_stack([metal_value, making_amount])


def load_trained_model(model_path: str | None = None) -> Any:
    """Load the serialized scikit-learn regression model from disk."""
    resolved_path = model_path or DEFAULT_MODEL_PATH
    return joblib.load(resolved_path)


def predict_jewellery_price(
    model: Any,
    weight_g: float,
    karat: float,
    making_pct: float,
    gold_rate_index: float,
) -> dict[str, float]:
    """Predict the retail price and return full pricing breakdown for one piece."""
    is_valid, message = validate_inputs(weight_g, karat)
    if not is_valid:
        raise ValueError(message)

    pricing = compute_gold_pricing(weight_g, karat, making_pct, gold_rate_index)
    features = np.array([[pricing["metal_value"], pricing["making_amount"]]], dtype=np.float64)
    predicted_price = float(model.predict(features)[0])

    return {
        "rate_per_gram": float(pricing["rate_per_gram"]),
        "pure_gold_g": float(pricing["pure_gold_g"]),
        "metal_value": float(pricing["metal_value"]),
        "making_amount": float(pricing["making_amount"]),
        "formula_price": float(pricing["final_price"]),
        "predicted_price": predicted_price,
    }


def format_inr(amount: float, decimals: int = 0) -> str:
    """Format a numeric amount as Indian Rupees with Indian thousands grouping."""
    sign = "-" if amount < 0 else ""
    abs_val = abs(amount)

    if decimals > 0:
        formatted = f"{abs_val:.{decimals}f}"
        integer_part, decimal_part = formatted.split(".")
        suffix = f".{decimal_part}"
    else:
        integer_part = str(int(round(abs_val)))
        suffix = ""

    if len(integer_part) <= 3:
        grouped = integer_part
    else:
        last_three = integer_part[-3:]
        remaining = integer_part[:-3]
        groups = []
        while len(remaining) > 2:
            groups.append(remaining[-2:])
            remaining = remaining[:-2]
        if remaining:
            groups.append(remaining)
        grouped = ",".join(reversed(groups)) + "," + last_three

    return f"{sign}₹{grouped}{suffix}"
