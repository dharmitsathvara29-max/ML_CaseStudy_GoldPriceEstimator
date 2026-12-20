"""Generate the 8-piece verification table comparing expected formula vs app model prices."""

from __future__ import annotations

import os
import sys

import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.pricing import load_trained_model, predict_jewellery_price

TEST_PIECES = [
    {"piece_id": "P01_typical_22k_ring",   "weight_g": 8.0,   "karat": 22, "making_pct": 12.0, "gold_rate_index": 100.0},
    {"piece_id": "P02_boundary_14k",       "weight_g": 10.0,  "karat": 14, "making_pct": 15.0, "gold_rate_index": 100.0},
    {"piece_id": "P03_boundary_24k",       "weight_g": 10.0,  "karat": 24, "making_pct": 8.0,  "gold_rate_index": 100.0},
    {"piece_id": "P04_small_weight_1g",    "weight_g": 1.0,   "karat": 22, "making_pct": 14.0, "gold_rate_index": 100.0},
    {"piece_id": "P05_large_weight_100g",  "weight_g": 100.0, "karat": 22, "making_pct": 10.0, "gold_rate_index": 100.0},
    {"piece_id": "P06_zero_making_0pct",   "weight_g": 15.0,  "karat": 24, "making_pct": 0.0,  "gold_rate_index": 100.0},
    {"piece_id": "P07_high_making_30pct",  "weight_g": 12.0,  "karat": 18, "making_pct": 30.0, "gold_rate_index": 100.0},
    {"piece_id": "P08_high_rate_index",    "weight_g": 20.0,  "karat": 22, "making_pct": 12.5, "gold_rate_index": 120.0},
]


def generate_test_table(output_csv: str | None = None) -> pd.DataFrame:
    """Run app prediction logic on 8 benchmark pieces and write tests/test_table.csv."""
    model = load_trained_model()
    rows = []

    for piece in TEST_PIECES:
        result = predict_jewellery_price(
            model=model,
            weight_g=piece["weight_g"],
            karat=piece["karat"],
            making_pct=piece["making_pct"],
            gold_rate_index=piece["gold_rate_index"],
        )
        expected_price = round(result["formula_price"], 2)
        app_price = round(result["predicted_price"], 2)
        difference_inr = round(app_price - expected_price, 2)
        difference_pct = round((difference_inr / expected_price) * 100.0, 4)

        rows.append(
            {
                "piece_id": piece["piece_id"],
                "weight_g": piece["weight_g"],
                "karat": piece["karat"],
                "making_pct": piece["making_pct"],
                "gold_rate_index": piece["gold_rate_index"],
                "expected_price": expected_price,
                "app_price": app_price,
                "difference_inr": difference_inr,
                "difference_pct": difference_pct,
            }
        )

    df = pd.DataFrame(rows)
    target_path = output_csv or os.path.join(os.path.dirname(__file__), "test_table.csv")
    df.to_csv(target_path, index=False)
    return df


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-flavored Markdown table without extra dependencies."""
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = [str(row[col]) for col in headers]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    table_df = generate_test_table()
    print(dataframe_to_markdown(table_df))
