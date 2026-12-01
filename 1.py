# -*- coding: utf-8 -*-
"""
Created on Sat Nov 28 20:09:47 2026

@author: niran
"""

from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(r"C:\Users\niran\OneDrive\Documents\project")
DATASET_PATH = PROJECT_DIR / "DataCoSupplyChainDataset.csv"
DESC_PATH = PROJECT_DIR / "DescriptionDataCoSupplyChain.csv"


def load_csv_safe(path: Path, nrows: int | None = None) -> pd.DataFrame:
    for enc in ("utf-8", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc, nrows=nrows, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode {path} with utf-8 or latin1.")


def main() -> None:
    desc_df = load_csv_safe(DESC_PATH)
    print("=== FIELD DESCRIPTIONS ===")
    print(desc_df.to_string(index=False))

    sample_df = load_csv_safe(DATASET_PATH, nrows=5000)
    print("\n=== SAMPLE SHAPE ===", sample_df.shape)
    print("\n=== ALL COLUMN NAMES ===")
    print(list(sample_df.columns))

    print("\n=== DATA TYPES ===")
    print(sample_df.dtypes.to_string())

    missing = sample_df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    print("\n=== MISSING VALUES IN SAMPLE ===")
    print(missing if not missing.empty else "No missing values in sample.")

    delivery_cols = [
        c for c in sample_df.columns
        if any(k in c.lower() for k in ["shipping", "delivery", "days", "status", "date"])
    ]
    print("\n=== SHIPPING / DELIVERY / DATE COLUMNS PREVIEW ===")
    print(sample_df[delivery_cols].head(5).to_string())


if __name__ == "__main__":
    main()