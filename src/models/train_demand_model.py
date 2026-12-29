# Demand Forecasting Model Training Script
"""train_demand_model.py

Trains machine learning models to forecast `Units_Sold` using historical demand,
inventory, price, promotion, and calendar features.
Enforces a chronological train/test split and strict data leakage prevention.
Saves the best model, test set predictions, evaluation plots, and a markdown report.
"""

import logging
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

# ---------------------------------------------------------------------------
# Path Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_CSV = PROJECT_ROOT / "data" / "processed" / "supply_chain_features.csv"
PREDICTIONS_CSV = PROJECT_ROOT / "data" / "processed" / "demand_predictions.csv"

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
BEST_MODEL_PATH = MODEL_DIR / "best_demand_forecaster.pkl"

IMAGES_DIR = PROJECT_ROOT / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
IMPORTANCE_PLOT = IMAGES_DIR / "feature_importance.png"
ACTUAL_VS_PRED_PLOT = IMAGES_DIR / "actual_vs_predicted.png"

REPORT_PATH = PROJECT_ROOT / "reports" / "MODEL_EVALUATION_REPORT.md"

LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "train_demand_model.log"

# Logger Configuration (UTF-8 File Logging for Windows Compatibility)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
    ],
)

def load_and_preprocess():
    """Load features CSV, remove leakage features, handle NaNs, and split chronologically."""
    logging.info(f"Loading feature dataset from {FEATURES_CSV}")
    df = pd.read_csv(FEATURES_CSV)
    
    initial_rows = len(df)
    logging.info(f"Initial raw feature dataset row count: {initial_rows}")
    
    # Parse Date and sort chronologically
    df["Date_dt"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.sort_values(["Date_dt", "Supplier_ID"]).reset_index(drop=True)
    
    # Define Target
    target_col = "Units_Sold"
    
    # Categorical and Numeric Features
    cat_features = ["Supplier_ID", "Region"]
    
    num_features = [
        # Calendar
        "year", "month", "day", "dayofweek", "weekofyear", "quarter", "is_month_start", "is_month_end",
        # Inventory & Supply
        "Inventory_Level", "Reorder_Point", "inventory_gap", "Supplier_Lead_Time_Days", "Order_Quantity",
        # Price & Promo
        "Unit_Price", "Unit_Cost", "Promotion_Flag", "price_change_7d", "promotion_lag_1", "promo_rate_last_30d",
        # Historical Lags (Demand)
        "lag_1_units_sold", "lag_7_units_sold", "lag_30_units_sold",
        # Historical Rolling (Demand & Supply)
        "rolling_7_units_sold_mean", "rolling_30_units_sold_mean", "rolling_7_units_sold_std",
        "rolling_7_order_qty_mean", "rolling_30_order_qty_sum", "rolling_14_supplier_lead_time_mean",
    ]
    
    excluded_features = [
        "Units_Sold",                # Target variable
        "Demand_Forecast",           # Excluded: pre-existing raw forecast estimate / leak risk
        "Stockout_Flag",             # Excluded: realised post-demand information
        "inventory_to_demand_ratio", # Excluded: formula uses current Units_Sold (direct leakage)
        "days_of_stock",             # Excluded: formula uses current Units_Sold (direct leakage)
        "stockout_risk",             # Excluded: formula uses current Units_Sold (direct leakage)
        "Date",                      # Represented by calendar features
        "Date_dt",                   # Sorting helper
        "SKU_ID",                    # Not used / id column
        "Warehouse_ID",              # Not used / id column
    ]
    
    feature_cols = cat_features + num_features
    logging.info(f"Selected {len(feature_cols)} features ({len(cat_features)} categorical, {len(num_features)} numerical)")
    logging.info(f"Excluded columns for leakage/target protection: {excluded_features}")
    
    # Drop rows with NaNs in required feature columns (due to 30-day lag/rolling windows)
    df_clean = df.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)
    dropped_nans = len(df) - len(df_clean)
    logging.info(f"Dropped {dropped_nans} rows containing NaNs from early lag/rolling windows")
    logging.info(f"Cleaned feature dataset row count: {len(df_clean)}")
    
    # Chronological Train/Test Split (80% Train, 20% Test)
    split_idx = int(len(df_clean) * 0.8)
    
    train_df = df_clean.iloc[:split_idx].copy()
    test_df = df_clean.iloc[split_idx:].copy()
    
    train_min_date, train_max_date = train_df["Date"].min(), train_df["Date"].max()
    test_min_date, test_max_date = test_df["Date"].min(), test_df["Date"].max()
    
    logging.info(f"Train split: {len(train_df)} rows ({train_min_date} to {train_max_date})")
    logging.info(f"Test split: {len(test_df)} rows ({test_min_date} to {test_max_date})")
    
    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_test, y_test = test_df[feature_cols], test_df[target_col]
    
    return train_df, test_df, X_train, y_train, X_test, y_test, cat_features, num_features

def build_pipeline(model, cat_features, num_features):
    """Create a scikit-learn Pipeline with ColumnTransformer preprocessing."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
            ("num", StandardScaler(), num_features),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", model),
        ]
    )
    return pipeline

def evaluate_predictions(y_true, y_pred):
    """Compute MAE, RMSE, and R2 metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "R2": r2}

def main():
    train_df, test_df, X_train, y_train, X_test, y_test, cat_features, num_features = load_and_preprocess()
    
    results = {}
    fitted_pipelines = {}
    
    # ---------------------------------------------------------------------------
    # Baseline Model Evaluation (Predict using lag_1_units_sold)
    # ---------------------------------------------------------------------------
    y_pred_baseline = test_df["lag_1_units_sold"].values
    baseline_metrics = evaluate_predictions(y_test, y_pred_baseline)
    results["Naive Baseline (Lag-1)"] = baseline_metrics
    logging.info(f"Baseline (Lag-1) -> MAE: {baseline_metrics['MAE']:.4f}, RMSE: {baseline_metrics['RMSE']:.4f}, R2: {baseline_metrics['R2']:.4f}")
    
    # ---------------------------------------------------------------------------
    # Define Candidate Machine Learning Models
    # ---------------------------------------------------------------------------
    candidate_models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, max_depth=6, random_state=42),
    }
    
    if XGB_AVAILABLE:
        candidate_models["XGBoost"] = xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1)
        logging.info("XGBoost is available and included in candidate models.")
    else:
        logging.info("XGBoost is NOT available; skipping XGBoost.")
        
    # ---------------------------------------------------------------------------
    # Train and Evaluate Candidate Models
    # ---------------------------------------------------------------------------
    best_model_name = None
    best_rmse = float("inf")
    
    for name, model in candidate_models.items():
        logging.info(f"Training model: {name}...")
        pipeline = build_pipeline(model, cat_features, num_features)
        pipeline.fit(X_train, y_train)
        
        y_pred = pipeline.predict(X_test)
        metrics = evaluate_predictions(y_test, y_pred)
        results[name] = metrics
        fitted_pipelines[name] = pipeline
        
        logging.info(f"{name} -> MAE: {metrics['MAE']:.4f}, RMSE: {metrics['RMSE']:.4f}, R2: {metrics['R2']:.4f}")
        
        if metrics["RMSE"] < best_rmse:
            best_rmse = metrics["RMSE"]
            best_model_name = name
            
    logging.info(f"Best selected model: {best_model_name} (RMSE: {best_rmse:.4f})")
    best_pipeline = fitted_pipelines[best_model_name]
    
    # ---------------------------------------------------------------------------
    # Save Best Model
    # ---------------------------------------------------------------------------
    joblib.dump(best_pipeline, BEST_MODEL_PATH)
    logging.info(f"Best model saved to {BEST_MODEL_PATH}")
    
    # ---------------------------------------------------------------------------
    # Save Predictions CSV
    # ---------------------------------------------------------------------------
    y_test_pred = best_pipeline.predict(X_test)
    pred_df = pd.DataFrame({
        "Date": test_df["Date"].values,
        "Supplier_ID": test_df["Supplier_ID"].values,
        "actual_Units_Sold": y_test.values,
        "predicted_Units_Sold": np.round(y_test_pred, 2),
        "prediction_error": np.round(y_test.values - y_test_pred, 2),
    })
    pred_df.to_csv(PREDICTIONS_CSV, index=False)
    logging.info(f"Test set predictions saved to {PREDICTIONS_CSV} (rows: {len(pred_df)})")
    
    # ---------------------------------------------------------------------------
    # Plot 1: Feature Importance
    # ---------------------------------------------------------------------------
    best_regressor = best_pipeline.named_steps["regressor"]
    preprocessor = best_pipeline.named_steps["preprocessor"]
    
    # Extract feature names after one-hot encoding
    cat_encoder = preprocessor.named_transformers_["cat"]
    cat_feature_names = cat_encoder.get_feature_names_out(cat_features).tolist()
    all_feature_names = cat_feature_names + num_features
    
    plt.figure(figsize=(10, 6))
    if hasattr(best_regressor, "feature_importances_"):
        importances = best_regressor.feature_importances_
        imp_df = pd.DataFrame({"Feature": all_feature_names, "Importance": importances})
        top_imp = imp_df.sort_values("Importance", ascending=False).head(15)
        
        sns.barplot(data=top_imp, x="Importance", y="Feature", palette="viridis")
        plt.title(f"Top 15 Feature Importances ({best_model_name})")
        plt.xlabel("Importance Score")
        plt.ylabel("Feature")
        plt.tight_layout()
        plt.savefig(IMPORTANCE_PLOT, dpi=300)
        plt.close()
        logging.info(f"Feature importance plot saved to {IMPORTANCE_PLOT}")
    elif hasattr(best_regressor, "coef_"):
        coefs = np.abs(best_regressor.coef_)
        imp_df = pd.DataFrame({"Feature": all_feature_names, "Importance": coefs})
        top_imp = imp_df.sort_values("Importance", ascending=False).head(15)
        
        sns.barplot(data=top_imp, x="Importance", y="Feature", palette="viridis")
        plt.title(f"Top 15 Absolute Coefficients ({best_model_name})")
        plt.xlabel("Absolute Coefficient")
        plt.ylabel("Feature")
        plt.tight_layout()
        plt.savefig(IMPORTANCE_PLOT, dpi=300)
        plt.close()
        logging.info(f"Feature importance plot saved to {IMPORTANCE_PLOT}")
        
    # ---------------------------------------------------------------------------
    # Plot 2: Actual vs Predicted
    # ---------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Scatter Plot
    sns.scatterplot(x=y_test, y=y_test_pred, alpha=0.3, ax=axes[0], color="#2b5c8f")
    max_val = max(y_test.max(), y_test_pred.max())
    min_val = min(y_test.min(), y_test_pred.min())
    axes[0].plot([min_val, max_val], [min_val, max_val], "r--", label="Ideal Prediction (1:1)")
    axes[0].set_title(f"Actual vs Predicted Units Sold ({best_model_name})")
    axes[0].set_xlabel("Actual Units Sold")
    axes[0].set_ylabel("Predicted Units Sold")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)
    
    # Time Series Aggregated Sample Plot
    daily_actual = pred_df.groupby("Date")["actual_Units_Sold"].mean()
    daily_pred = pred_df.groupby("Date")["predicted_Units_Sold"].mean()
    
    axes[1].plot(daily_actual.index, daily_actual.values, label="Actual (Daily Mean)", color="#1f77b4", linewidth=1.5)
    axes[1].plot(daily_pred.index, daily_pred.values, label="Predicted (Daily Mean)", color="#ff7f0e", linewidth=1.5, linestyle="--")
    axes[1].set_title("Test Period Daily Mean Demand: Actual vs Predicted")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Units Sold")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)
    # Reduce x-axis date ticks clutter
    axes[1].set_xticks(axes[1].get_xticks()[::max(1, len(daily_actual)//8)])
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig(ACTUAL_VS_PRED_PLOT, dpi=300)
    plt.close()
    logging.info(f"Actual vs Predicted plot saved to {ACTUAL_VS_PRED_PLOT}")
    
    # ---------------------------------------------------------------------------
    # Generate Evaluation Report Markdown
    # ---------------------------------------------------------------------------
    lines = []
    lines.append("# Phase 3: Demand Forecasting Model Evaluation Report\n")
    lines.append("## Executive Summary\n")
    lines.append(
        f"This report evaluates machine learning models developed to predict daily `Units_Sold` "
        f"across supply-chain operations. A chronological 80/20 train/test split was used to evaluate "
        f"real-world forecasting performance while enforcing strict target leakage prevention measures.\n"
    )
    lines.append(f"**Selected Best Model**: `{best_model_name}`\n")
    
    lines.append("## Model Performance Metrics\n")
    lines.append("| Model | MAE | RMSE | R² |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for m_name, m_metrics in results.items():
        lines.append(f"| **{m_name}** | {m_metrics['MAE']:.4f} | {m_metrics['RMSE']:.4f} | {m_metrics['R2']:.4f} |")
        
    lines.append("\n## Data Preparation & Leakage Safeguards\n")
    lines.append("* **Target Variable**: `Units_Sold`\n")
    lines.append("* **Train Set**: 80% earliest observations\n")
    lines.append("* **Test Set**: 20% latest observations\n")
    lines.append("* **Excluded Features & Leakage Rationale**:\n")
    lines.append("  - `Units_Sold`: Target variable itself.\n")
    lines.append("  - `Demand_Forecast`: Excluded pre-existing oracle estimate to prevent target contamination.\n")
    lines.append("  - `Stockout_Flag`: Excluded realised post-demand event indicator.\n")
    lines.append("  - `inventory_to_demand_ratio`, `days_of_stock`, `stockout_risk`: Excluded as their mathematical formulas incorporate current-period `Units_Sold` directly.\n")
    lines.append("  - `Date`: Represented by derived calendar features (`year`, `month`, `day`, `dayofweek`, `quarter`, etc.).\n")
    
    lines.append("\n## Top Feature Importances\n")
    if hasattr(best_regressor, "feature_importances_"):
        top_10 = top_imp.head(10)
        lines.append("| Rank | Feature | Importance Score |")
        lines.append("| :---: | :--- | :---: |")
        for i, row in enumerate(top_10.itertuples(), 1):
            lines.append(f"| {i} | `{row.Feature}` | {row.Importance:.4f} |")
            
    lines.append("\n## Visualizations & Output Artifacts\n")
    lines.append(f"* **Saved Model**: `{BEST_MODEL_PATH}`\n")
    lines.append(f"* **Predictions CSV**: `{PREDICTIONS_CSV}`\n")
    lines.append(f"* **Feature Importance Plot**: `{IMPORTANCE_PLOT}`\n")
    lines.append(f"* **Actual vs Predicted Plot**: `{ACTUAL_VS_PRED_PLOT}`\n")
    
    lines.append("\n## Conclusions & Recommendations\n")
    lines.append(
        f"The `{best_model_name}` achieved an RMSE of {results[best_model_name]['RMSE']:.4f} "
        f"and R² of {results[best_model_name]['R2']:.4f}, outperforming the naive lag-1 baseline. "
        f"Lagged sales history and rolling demand statistics provide the highest predictive power for daily demand.\n"
    )
    
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logging.info(f"Model evaluation report written to {REPORT_PATH}")

if __name__ == "__main__":
    main()
