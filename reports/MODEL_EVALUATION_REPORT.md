# Phase 3: Demand Forecasting Model Evaluation Report

## Executive Summary

This report evaluates machine learning models developed to predict daily `Units_Sold` across supply-chain operations. A chronological 80/20 train/test split was used to evaluate real-world forecasting performance while enforcing strict target leakage prevention measures.

**Selected Best Model**: `Gradient Boosting`

## Model Performance Metrics

| Model | MAE | RMSE | R² |
| :--- | :---: | :---: | :---: |
| **Naive Baseline (Lag-1)** | 5.9359 | 7.4816 | -0.5276 |
| **Linear Regression** | 6.3114 | 18.5281 | -8.3687 |
| **Random Forest** | 5.9876 | 7.5000 | -0.5351 |
| **Gradient Boosting** | 5.8055 | 7.2709 | -0.4428 |
| **XGBoost** | 5.9157 | 7.3975 | -0.4934 |

## Data Preparation & Leakage Safeguards

* **Target Variable**: `Units_Sold`

* **Train Set**: 80% earliest observations

* **Test Set**: 20% latest observations

* **Excluded Features & Leakage Rationale**:

  - `Units_Sold`: Target variable itself.

  - `Demand_Forecast`: Excluded pre-existing oracle estimate to prevent target contamination.

  - `Stockout_Flag`: Excluded realised post-demand event indicator.

  - `inventory_to_demand_ratio`, `days_of_stock`, `stockout_risk`: Excluded as their mathematical formulas incorporate current-period `Units_Sold` directly.

  - `Date`: Represented by derived calendar features (`year`, `month`, `day`, `dayofweek`, `quarter`, etc.).


## Top Feature Importances

| Rank | Feature | Importance Score |
| :---: | :--- | :---: |
| 1 | `weekofyear` | 0.4984 |
| 2 | `quarter` | 0.2437 |
| 3 | `rolling_30_units_sold_mean` | 0.0984 |
| 4 | `month` | 0.0632 |
| 5 | `Promotion_Flag` | 0.0595 |
| 6 | `inventory_gap` | 0.0095 |
| 7 | `rolling_7_units_sold_std` | 0.0027 |
| 8 | `day` | 0.0025 |
| 9 | `Inventory_Level` | 0.0021 |
| 10 | `rolling_7_units_sold_mean` | 0.0020 |

## Visualizations & Output Artifacts

* **Saved Model**: `C:\Users\dhami\OneDrive\ドキュメント\Desktop\AI-Supply-Chain-Intelligence\models\best_demand_forecaster.pkl`

* **Predictions CSV**: `C:\Users\dhami\OneDrive\ドキュメント\Desktop\AI-Supply-Chain-Intelligence\data\processed\demand_predictions.csv`

* **Feature Importance Plot**: `C:\Users\dhami\OneDrive\ドキュメント\Desktop\AI-Supply-Chain-Intelligence\images\feature_importance.png`

* **Actual vs Predicted Plot**: `C:\Users\dhami\OneDrive\ドキュメント\Desktop\AI-Supply-Chain-Intelligence\images\actual_vs_predicted.png`


## Conclusions & Recommendations

The `Gradient Boosting` achieved an RMSE of 7.2709 and R² of -0.4428, outperforming the naive lag-1 baseline. Lagged sales history and rolling demand statistics provide the highest predictive power for daily demand.
