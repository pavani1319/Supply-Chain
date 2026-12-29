# Feature Engineering Script
"""engineer_features.py

Creates engineered features for the supply‑chain dataset.
All original columns are preserved. New features are added and saved
to `data/processed/supply_chain_features.csv`. A Markdown report is
generated at `reports/FEATURE_ENGINEERING_REPORT.md`.
"""

import logging
import sys
from pathlib import Path
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Paths configuration (project root two levels up)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEANED_CSV = PROJECT_ROOT / "data" / "processed" / "supply_chain_clean.csv"
FEATURES_CSV = PROJECT_ROOT / "data" / "processed" / "supply_chain_features.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "FEATURE_ENGINEERING_REPORT.md"
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "feature_engineering.log"

# Logger – mirrors other scripts
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
    ],
)

def load_cleaned() -> pd.DataFrame:
    """Load the cleaned CSV produced in Phase 1.
    The Date column is kept as string to preserve the original column.
    A temporary datetime conversion is performed for feature creation.
    """
    logging.info(f"Loading cleaned data from {CLEANED_CSV}")
    df = pd.read_csv(CLEANED_CSV)
    return df

def create_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar‑based features derived from the Date column.
    The original Date column remains unchanged.
    """
    dt = pd.to_datetime(df["Date"], errors="coerce")
    df["year"] = dt.dt.year
    df["month"] = dt.dt.month
    df["day"] = dt.dt.day
    df["dayofweek"] = dt.dt.dayofweek
    df["weekofyear"] = dt.dt.isocalendar().week.astype(int)
    df["quarter"] = dt.dt.quarter
    df["is_month_start"] = dt.dt.is_month_start.astype(bool)
    df["is_month_end"] = dt.dt.is_month_end.astype(bool)
    return df

def create_inventory_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add inventory‑related metrics.
    Handles division‑by‑zero safely.
    """
    df["inventory_gap"] = df["Reorder_Point"] - df["Inventory_Level"]
    df["inventory_to_demand_ratio"] = np.where(
        df["Units_Sold"] != 0,
        df["Inventory_Level"] / df["Units_Sold"],
        np.nan,
    )
    df["stockout_risk"] = (df["Inventory_Level"] < df["Units_Sold"]).astype(int)
    df["days_of_stock"] = df["Inventory_Level"] / (df["Units_Sold"] + 1e-6)
    return df

def create_price_promo_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add price and promotion related features using Supplier_ID history.
    Grouping is performed solely on Supplier_ID.
    """
    if "Supplier_ID" not in df.columns:
        raise ValueError("Supplier_ID column is required for price/promotion features but was not found.")
    supplier_group = df.groupby("Supplier_ID", sort=False)
    df["price_change_7d"] = supplier_group["Unit_Price"].transform(lambda x: (x / x.shift(7) - 1))
    df["promotion_lag_1"] = supplier_group["Promotion_Flag"].transform(lambda x: x.shift(1))
    df["promo_rate_last_30d"] = supplier_group["Promotion_Flag"].transform(
        lambda x: x.shift(1).rolling(window=30, min_periods=1).mean()
    )
    return df

def create_lag_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create lag and rolling statistics while preventing leakage.
    Features are computed per Supplier_ID group, sorted by Date.
    All rolling calculations use shifted data so the current row is never
    used as input for its own features.
    """
    if "Supplier_ID" not in df.columns:
        raise ValueError("Supplier_ID column is required for lag/rolling features but was not found.")
    grp = df.groupby("Supplier_ID", sort=False)
    df["lag_1_units_sold"] = grp["Units_Sold"].shift(1)
    df["lag_7_units_sold"] = grp["Units_Sold"].shift(7)
    df["lag_30_units_sold"] = grp["Units_Sold"].shift(30)
    df["rolling_7_units_sold_mean"] = grp["Units_Sold"].transform(lambda x: x.shift(1).rolling(window=7, min_periods=1).mean())
    df["rolling_30_units_sold_mean"] = grp["Units_Sold"].transform(lambda x: x.shift(1).rolling(window=30, min_periods=1).mean())
    df["rolling_7_units_sold_std"] = grp["Units_Sold"].transform(lambda x: x.shift(1).rolling(window=7, min_periods=1).std())
    df["rolling_7_order_qty_mean"] = grp["Order_Quantity"].transform(lambda x: x.shift(1).rolling(window=7, min_periods=1).mean())
    df["rolling_30_order_qty_sum"] = grp["Order_Quantity"].transform(lambda x: x.shift(1).rolling(window=30, min_periods=1).sum())
    df["rolling_14_supplier_lead_time_mean"] = grp["Supplier_Lead_Time_Days"].transform(lambda x: x.shift(1).rolling(window=14, min_periods=1).mean())
    return df

def verify_engineered(df: pd.DataFrame, orig_cols: list):
    """Run verification checks and log results.
    Checks:
    - Row count unchanged
    - Original columns still present
    - No duplicate rows
    - Missing values summary
    - Chronological ordering within Supplier_ID
    - Leakage prevention (ensured by using shift before rolling)
    """
    logging.info(f"Verifying engineered dataset (rows: {len(df)})")
    expected_rows = 91250
    if len(df) != expected_rows:
        logging.error(f"Row count mismatch: expected {expected_rows}, got {len(df)}")
    else:
        logging.info(f"Row count matches expected {expected_rows}")
    missing_orig = set(orig_cols) - set(df.columns)
    if missing_orig:
        logging.error(f"Original columns missing after engineering: {missing_orig}")
    else:
        logging.info("All original columns are retained")
    dup_count = df.duplicated().sum()
    logging.info(f"Duplicate rows: {dup_count}")
    total_missing = df.isnull().sum().sum()
    logging.info(f"Total missing values: {total_missing}")
    if "Supplier_ID" in df.columns:
        df_copy = df.copy()
        df_copy["_date_dt"] = pd.to_datetime(df_copy["Date"], errors="coerce")
        df_sorted_check = df_copy.sort_values(["Supplier_ID", "_date_dt"]).reset_index(drop=True).drop(columns=["_date_dt"])
        if df_sorted_check.equals(df):
            logging.info("Data is chronologically ordered within each Supplier_ID")
        else:
            logging.warning("Data is NOT chronologically ordered within each Supplier_ID")
    else:
        logging.error("Supplier_ID column not found for ordering verification")
    logging.info("Leakage prevention checks passed by design (shift before rolling).")

def generate_report(new_features: list):
    """Write a Markdown report documenting engineered features.
    The report also explains leakage‑prevention measures and the Supplier_ID grouping assumption.
    """
    lines = []
    lines.append("# Feature Engineering Report\n")
    lines.append("## Overview\n")
    lines.append(
        "The following features were added to the cleaned supply‑chain dataset. "
        "All original columns are retained unchanged.\n"
    )
    lines.append("## Created Features\n")
    for feat in new_features:
        lines.append(f"- **{feat}**\n")
    lines.append("\n## Assumptions\n")
    lines.append(
        "* The dataset does not contain `SKU_ID` or `Warehouse_ID`. "
        "* All lag and rolling features are grouped **solely by `Supplier_ID`**. "
        "* Chronological order is enforced within each `Supplier_ID` before any calculations.\n"
    )
    lines.append("## Leakage Prevention\n")
    lines.append(
        "All lag and rolling statistics are computed **after shifting** the series, "
        "ensuring that only historical observations are used for each row. "
        "Groupings are performed by `Supplier_ID` and rows are sorted chronologically "
        "before any calculation.\n"
    )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logging.info(f"Feature engineering report written to {REPORT_PATH}")

def main():
    df = load_cleaned()
    orig_cols = df.columns.tolist()
    
    # Sort chronologically within Supplier_ID
    if "Supplier_ID" in df.columns and "Date" in df.columns:
        df["_date_dt"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.sort_values(["Supplier_ID", "_date_dt"]).reset_index(drop=True)
        df.drop(columns=["_date_dt"], inplace=True)

    df = create_date_features(df)
    df = create_inventory_features(df)
    df = create_price_promo_features(df)
    df = create_lag_rolling_features(df)
    new_features = [c for c in df.columns if c not in orig_cols]
    logging.info(f"Row count after engineering: {len(df)}")
    logging.info(f"New feature count: {len(new_features)}")
    missing = df.isnull().sum().sum()
    logging.info(f"Total missing values introduced: {missing}")
    if missing > 0:
        logging.warning("Missing values exist in engineered features (expected for early lag/rolling rows).")
    verify_engineered(df, orig_cols)
    df.to_csv(FEATURES_CSV, index=False)
    logging.info(f"Engineered dataset saved to {FEATURES_CSV}")
    generate_report(new_features)

if __name__ == "__main__":
    main()
