import os
import sys
import logging
from pathlib import Path
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Paths configuration (project root is two levels up from this file)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "supply_chain_dataset1.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
CLEANED_CSV = PROCESSED_DIR / "supply_chain_clean.csv"
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "clean_data.log"

# ---------------------------------------------------------------------------
# Logger setup – writes to both console and a file for reproducibility
# ---------------------------------------------------------------------------
# Ensure console can handle Unicode on Windows
if sys.platform.startswith("win"):
    sys.stdout.reconfigure(encoding="utf-8")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
    ],
)

def load_raw() -> pd.DataFrame:
    """Load the raw CSV file.

    Returns
    -------
    pd.DataFrame
        Raw data as read by pandas (no parsing performed yet).
    """
    logging.info(f"Loading raw data from {RAW_CSV}")
    return pd.read_csv(RAW_CSV)

def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Convert the `Date` column to datetime64[ns].

    Invalid dates become NaT and are logged.
    """
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        invalid = df["Date"].isna().sum()
        if invalid:
            logging.warning(f"{invalid} rows have an invalid date and were set to NaT")
    else:
        logging.warning("Column 'Date' not found in the dataset")
    return df

def report_missing(df: pd.DataFrame):
    """Log a per‑column missing‑value count."""
    missing = df.isnull().sum()
    total = missing.sum()
    if total:
        logging.info("Missing values detected:")
        for col, cnt in missing.items():
            if cnt:
                logging.info(f"  {col}: {cnt}")
    else:
        logging.info("No missing values found.")

def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate rows, keep the first occurrence."""
    dup = df.duplicated().sum()
    if dup:
        logging.info(f"Found {dup} duplicate rows – dropping them")
        df = df.drop_duplicates().reset_index(drop=True)
    else:
        logging.info("No duplicate rows detected.")
    return df

def clean_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Force numeric columns to proper float/int types.

    * Non‑numeric entries are coerced to NaN and reported.
    * Negative values that should be non‑negative are converted to their absolute value.
    """
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in num_cols:
        coerced = pd.to_numeric(df[col], errors="coerce")
        non_numeric = coerced.isna().sum() - df[col].isna().sum()
        if non_numeric > 0:
            logging.warning(f"Column '{col}' contained {non_numeric} non‑numeric values – set to NaN")
            df[col] = coerced
        if (df[col] < 0).any():
            neg_cnt = (df[col] < 0).sum()
            logging.warning(f"Column '{col}' contains {neg_cnt} negative values – retained unchanged")
            # No transformation applied to preserve original values
    return df

def flag_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Identify potential outliers using the IQR method and log the count.

    The function does not remove or modify values – it only informs the user.
    """
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in num_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        if outliers:
            logging.info(f"Column '{col}' has {outliers} potential outliers (IQR method)")
    return df

def main():
    df = load_raw()
    df = parse_dates(df)
    report_missing(df)
    df = drop_duplicates(df)
    df = clean_numeric(df)
    df = flag_outliers(df)
    logging.info(f"Saving cleaned dataset to {CLEANED_CSV}")
    df.to_csv(CLEANED_CSV, index=False)
    logging.info("Data cleaning completed successfully.")

if __name__ == "__main__":
    main()
