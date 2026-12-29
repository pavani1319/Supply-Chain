# Model Inference & Feature Transformation Pipeline
"""inference.py

Provides utility functions to:
1. Load trained machine learning models and processed prediction data.
2. Validate raw uploaded supply chain CSV schemas.
3. Transform raw data into the 30 engineered features expected by the model.
4. Generate real-time demand predictions.
"""

import logging
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

# ---------------------------------------------------------------------------
# Path Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "best_demand_forecaster.pkl"
PREDICTIONS_CSV = PROJECT_ROOT / "data" / "processed" / "demand_predictions.csv"
FEATURES_CSV = PROJECT_ROOT / "data" / "processed" / "supply_chain_features.csv"
CLEANED_CSV = PROJECT_ROOT / "data" / "processed" / "supply_chain_clean.csv"

# Mandatory columns for raw uploaded dataset schema validation
REQUIRED_RAW_COLUMNS = [
    "Date",
    "Supplier_ID",
    "Region",
    "Units_Sold",
    "Inventory_Level",
    "Supplier_Lead_Time_Days",
    "Reorder_Point",
    "Order_Quantity",
    "Unit_Cost",
    "Unit_Price",
    "Promotion_Flag",
]

# 30 Feature columns expected by best_demand_forecaster.pkl
EXPECTED_MODEL_FEATURES = [
    "Supplier_ID", "Region",
    "year", "month", "day", "dayofweek", "weekofyear", "quarter", "is_month_start", "is_month_end",
    "Inventory_Level", "Reorder_Point", "inventory_gap", "Supplier_Lead_Time_Days", "Order_Quantity",
    "Unit_Price", "Unit_Cost", "Promotion_Flag", "price_change_7d", "promotion_lag_1", "promo_rate_last_30d",
    "lag_1_units_sold", "lag_7_units_sold", "lag_30_units_sold",
    "rolling_7_units_sold_mean", "rolling_30_units_sold_mean", "rolling_7_units_sold_std",
    "rolling_7_order_qty_mean", "rolling_30_order_qty_sum", "rolling_14_supplier_lead_time_mean",
]

def load_trained_model():
    """Load the trained machine learning pipeline."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}")
    return joblib.load(MODEL_PATH)

def load_dataset():
    """Load and merge predictions CSV with engineered features for dashboard analytics."""
    if not PREDICTIONS_CSV.exists() or not FEATURES_CSV.exists():
        raise FileNotFoundError("Processed predictions or features CSV file missing.")
    
    df_feat = pd.read_csv(FEATURES_CSV)
    df_pred = pd.read_csv(PREDICTIONS_CSV)
    
    # Merge prediction metrics into the feature dataset
    # Avoid duplicate column issues by dropping overlapping actual_Units_Sold if present
    if "predicted_Units_Sold" not in df_feat.columns:
        # Match on Date and Supplier_ID
        merged_df = pd.merge(
            df_feat,
            df_pred[["Date", "Supplier_ID", "predicted_Units_Sold", "prediction_error"]],
            on=["Date", "Supplier_ID"],
            how="inner",
        )
    else:
        merged_df = df_feat
        
    return merged_df

def validate_raw_csv(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """Validate that uploaded DataFrame contains all required raw supply-chain columns.
    
    Returns (is_valid, missing_columns)
    """
    missing = [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]
    is_valid = len(missing) == 0
    return is_valid, missing

def transform_raw_to_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Apply Phase 2 feature engineering transformations to a raw supply chain DataFrame.
    
    Constructs all calendar, lag, and rolling features grouped by Supplier_ID.
    """
    df = df_raw.copy()
    
    # Ensure Date sorting within Supplier_ID
    df["_dt"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.sort_values(["Supplier_ID", "_dt"]).reset_index(drop=True)
    
    # 1. Calendar Features
    df["year"] = df["_dt"].dt.year
    df["month"] = df["_dt"].dt.month
    df["day"] = df["_dt"].dt.day
    df["dayofweek"] = df["_dt"].dt.dayofweek
    df["weekofyear"] = df["_dt"].dt.isocalendar().week.astype(int)
    df["quarter"] = df["_dt"].dt.quarter
    df["is_month_start"] = df["_dt"].dt.is_month_start.astype(bool)
    df["is_month_end"] = df["_dt"].dt.is_month_end.astype(bool)
    
    # 2. Inventory Metrics
    df["inventory_gap"] = df["Reorder_Point"] - df["Inventory_Level"]
    
    # 3. Price & Promo Features
    grp = df.groupby("Supplier_ID", sort=False)
    df["price_change_7d"] = grp["Unit_Price"].transform(lambda x: (x / x.shift(7) - 1))
    df["promotion_lag_1"] = grp["Promotion_Flag"].transform(lambda x: x.shift(1))
    df["promo_rate_last_30d"] = grp["Promotion_Flag"].transform(
        lambda x: x.shift(1).rolling(window=30, min_periods=1).mean()
    )
    
    # 4. Lag & Rolling Demand Features (Shifted to prevent leakage)
    df["lag_1_units_sold"] = grp["Units_Sold"].shift(1)
    df["lag_7_units_sold"] = grp["Units_Sold"].shift(7)
    df["lag_30_units_sold"] = grp["Units_Sold"].shift(30)
    
    df["rolling_7_units_sold_mean"] = grp["Units_Sold"].transform(lambda x: x.shift(1).rolling(7, min_periods=1).mean())
    df["rolling_30_units_sold_mean"] = grp["Units_Sold"].transform(lambda x: x.shift(1).rolling(30, min_periods=1).mean())
    df["rolling_7_units_sold_std"] = grp["Units_Sold"].transform(lambda x: x.shift(1).rolling(7, min_periods=1).std())
    df["rolling_7_order_qty_mean"] = grp["Order_Quantity"].transform(lambda x: x.shift(1).rolling(7, min_periods=1).mean())
    df["rolling_30_order_qty_sum"] = grp["Order_Quantity"].transform(lambda x: x.shift(1).rolling(30, min_periods=1).sum())
    df["rolling_14_supplier_lead_time_mean"] = grp["Supplier_Lead_Time_Days"].transform(lambda x: x.shift(1).rolling(14, min_periods=1).mean())
    
    df.drop(columns=["_dt"], inplace=True)
    return df

def predict_demand(df_features: pd.DataFrame, model=None) -> pd.DataFrame:
    """Run model inference on a feature DataFrame and append predictions."""
    if model is None:
        model = load_trained_model()
        
    df_clean = df_features.dropna(subset=EXPECTED_MODEL_FEATURES).copy()
    
    X = df_clean[EXPECTED_MODEL_FEATURES]
    preds = model.predict(X)
    
    df_clean["predicted_Units_Sold"] = np.round(preds, 2)
    if "Units_Sold" in df_clean.columns:
        df_clean["prediction_error"] = np.round(df_clean["Units_Sold"] - df_clean["predicted_Units_Sold"], 2)
        
    return df_clean
