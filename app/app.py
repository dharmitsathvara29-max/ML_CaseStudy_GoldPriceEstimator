"""Streamlit web application for estimating retail gold jewellery prices."""

from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import streamlit as st

# Ensure app directory is importable when run via `streamlit run app/app.py`
APP_DIR = os.path.abspath(os.path.dirname(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from pricing import (
    BASE_RATE,
    format_inr,
    load_trained_model,
    predict_jewellery_price,
    validate_inputs,
)

MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "gold_model.pkl"))
TEST_MAE_DISPLAY = "₹1,376.43 (0.85% of mean price)"

st.set_page_config(
    page_title="Gold Jewellery Price Estimator",
    page_icon="🪙",
    layout="centered",
)


@st.cache_resource
def get_model():
    """Load and cache the trained scikit-learn regression model."""
    return load_trained_model(MODEL_PATH)


def render_breakdown_chart(metal_value: float, making_amount: float) -> plt.Figure:
    """Create a horizontal bar chart showing Metal Value vs Making Charge."""
    labels = ["Metal Value", "Making Charge"]
    values = [metal_value, making_amount]
    colors = ["#D4AF37", "#4A7C59"]

    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    bars = ax.barh(labels, values, color=colors, edgecolor="#333333", height=0.5)
    ax.invert_yaxis()
    ax.set_xlabel("Amount (INR)")
    ax.set_title("Price Component Breakdown")
    ax.grid(axis="x", alpha=0.25)

    max_val = max(values) if max(values) > 0 else 1.0
    ax.set_xlim(0, max_val * 1.25)

    for bar, val in zip(bars, values):
        ax.text(
            val + max_val * 0.02,
            bar.get_y() + bar.get_height() / 2,
            format_inr(val),
            va="center",
            fontsize=10,
            fontweight="bold",
        )

    plt.tight_layout()
    return fig


def main() -> None:
    """Render the Gold Jewellery Price Estimator Streamlit interface."""
    st.title("🪙 Gold Jewellery Price Estimator")
    st.caption("Quick retail price breakdown for metal value and making charges.")

    with st.sidebar:
        st.header("Jewellery Specifications")
        weight_g = st.number_input(
            "Weight (grams)",
            min_value=0.1,
            max_value=500.0,
            value=10.0,
            step=0.1,
            help="Gross weight of the gold piece in grams.",
        )
        karat = st.number_input(
            "Purity (Karat)",
            min_value=1,
            max_value=30,
            value=22,
            step=1,
            help="Supported retail gold purity range: 14K to 24K.",
        )
        making_pct = st.slider(
            "Making Charge (%)",
            min_value=0.0,
            max_value=30.0,
            value=12.0,
            step=0.5,
            help="Percentage applied on the metal value.",
        )
        gold_rate_index = st.number_input(
            "Gold Rate Index",
            min_value=1.0,
            max_value=500.0,
            value=100.0,
            step=0.5,
            help="Daily rate index where 100 equals ₹7,000/g for 24K gold.",
        )
        current_24k_rate = BASE_RATE * gold_rate_index / 100.0
        st.caption(f"24K rate at index {gold_rate_index:.1f}: {format_inr(current_24k_rate)}/g")

    # Input validation: block out-of-range karat or non-positive weight
    if weight_g <= 0:
        st.error("Weight must be greater than 0 grams")
        st.stop()

    is_valid, error_message = validate_inputs(weight_g, karat)
    if not is_valid:
        st.error(error_message)
        st.stop()

    model = get_model()
    result = predict_jewellery_price(
        model=model,
        weight_g=float(weight_g),
        karat=float(karat),
        making_pct=float(making_pct),
        gold_rate_index=float(gold_rate_index),
    )

    metal_value = result["metal_value"]
    making_amount = result["making_amount"]
    predicted_price = result["predicted_price"]
    formula_price = result["formula_price"]
    pure_gold_g = result["pure_gold_g"]
    rate_per_gram = result["rate_per_gram"]

    # Three primary metric cards
    col1, col2, col3 = st.columns(3)
    col1.metric("Metal Value", format_inr(metal_value))
    col2.metric("Making Charge", format_inr(making_amount))
    col3.metric("Total Price", format_inr(predicted_price))

    st.divider()

    # Cost breakdown section
    st.subheader("Cost Breakdown")
    total_formula = metal_value + making_amount
    metal_share = (metal_value / total_formula * 100.0) if total_formula > 0 else 0.0
    making_share = (making_amount / total_formula * 100.0) if total_formula > 0 else 0.0

    b1, b2 = st.columns(2)
    b1.write(f"**Pure Gold Content:** `{pure_gold_g:.3f} g` ({karat}K / 24K)")
    b1.write(f"**24K Rate per Gram:** `{format_inr(rate_per_gram)}/g`")
    b2.write(f"**Metal Value Share:** `{metal_share:.1f}%` ({format_inr(metal_value)})")
    b2.write(f"**Making Charge Share:** `{making_share:.1f}%` ({format_inr(making_amount)})")

    fig = render_breakdown_chart(metal_value, making_amount)
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    # Transparency check comparing model prediction with exact formula
    diff_inr = predicted_price - formula_price
    diff_sign = "+" if diff_inr >= 0 else "-"
    st.caption(
        f"**Model vs exact formula:** Model {format_inr(predicted_price)} | "
        f"Formula {format_inr(formula_price)} | "
        f"Difference {diff_sign}{format_inr(abs(diff_inr))}"
    )

    with st.expander("Why the model must match the shop's rate sheet"):
        st.markdown(
            """
- **Training-data patterns vs shop billing conventions:** The model only knows the patterns in its training data. If the shop's real rate sheet uses different conventions (e.g., 22K = 91.6% instead of 22/24, wastage charges, GST, hallmarking fees, or per-gram flat making charges), predictions will drift from actual billing.
- **Daily gold rate changes:** Gold rates change daily, so the rate must always be an explicit live input (or the model must be retrained and recalibrated regularly).
- **Authority and tolerance checks:** The exact rate-sheet formula remains the authority for billing; the model is a fast estimator and cross-check. Any gap above a set tolerance (e.g., 2%) should trigger a manual review.
- **Ongoing recalibration:** Recalibrate periodically on the shop's own real sales invoices and track prediction error over time.
"""
        )

    st.divider()
    st.caption(f"Model Test MAE: {TEST_MAE_DISPLAY} | Engineered LinearRegression (Metal Value + Making Charge)")


if __name__ == "__main__":
    main()
