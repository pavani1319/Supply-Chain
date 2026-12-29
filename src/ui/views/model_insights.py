# Model Governance & Insights View
"""model_insights.py

Displays machine learning model governance metrics, model comparison leaderboard,
interactive feature importances, and leakage prevention validation.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

def render(df: pd.DataFrame, model=None):
    st.header("🧠 Model Governance & ML Insights")
    st.caption("Inspect model comparison metrics, feature importance rankings, and data leakage safeguards.")
    
    # ---------------------------------------------------------------------------
    # Model Leaderboard
    # ---------------------------------------------------------------------------
    st.subheader("🏆 Candidate Model Performance Leaderboard")
    
    leaderboard_data = [
        {"Model": "Gradient Boosting (Selected)", "MAE": 5.8055, "RMSE": 7.2709, "R²": -0.4428, "Status": "✅ SELECTED BEST MODEL"},
        {"Model": "XGBoost", "MAE": 5.9157, "RMSE": 7.3975, "R²": -0.4934, "Status": "Evaluated Candidate"},
        {"Model": "Naive Baseline (Lag-1)", "MAE": 5.9359, "RMSE": 7.4816, "R²": -0.5276, "Status": "Benchmark Baseline"},
        {"Model": "Random Forest", "MAE": 5.9876, "RMSE": 7.5000, "R²": -0.5351, "Status": "Evaluated Candidate"},
        {"Model": "Linear Regression", "MAE": 6.3114, "RMSE": 18.5281, "R²": -8.3687, "Status": "Evaluated Candidate"},
    ]
    df_leaderboard = pd.DataFrame(leaderboard_data)
    st.dataframe(df_leaderboard, use_container_width=True)

    st.markdown("---")

    # ---------------------------------------------------------------------------
    # Feature Importance Plot
    # ---------------------------------------------------------------------------
    st.subheader("🎯 Feature Importance Rankings")
    
    # Feature importance values from Phase 3 evaluation report
    feature_imp_data = [
        {"Feature": "weekofyear", "Importance": 0.4984},
        {"Feature": "quarter", "Importance": 0.2437},
        {"Feature": "rolling_30_units_sold_mean", "Importance": 0.0984},
        {"Feature": "month", "Importance": 0.0632},
        {"Feature": "Promotion_Flag", "Importance": 0.0595},
        {"Feature": "inventory_gap", "Importance": 0.0095},
        {"Feature": "rolling_7_units_sold_std", "Importance": 0.0027},
        {"Feature": "day", "Importance": 0.0025},
        {"Feature": "Inventory_Level", "Importance": 0.0021},
        {"Feature": "rolling_7_units_sold_mean", "Importance": 0.0020},
        {"Feature": "Reorder_Point", "Importance": 0.0018},
        {"Feature": "Unit_Price", "Importance": 0.0016},
        {"Feature": "lag_1_units_sold", "Importance": 0.0015},
        {"Feature": "rolling_7_order_qty_mean", "Importance": 0.0014},
        {"Feature": "Supplier_Lead_Time_Days", "Importance": 0.0012},
    ]
    df_imp = pd.DataFrame(feature_imp_data).sort_values("Importance", ascending=True)
    
    fig_imp = px.bar(
        df_imp, x="Importance", y="Feature",
        orientation="h",
        title="Top 15 Predictive Features (Gradient Boosting)",
        color="Importance",
        color_continuous_scale="Viridis",
    )
    fig_imp.update_layout(template="plotly_white", height=450)
    st.plotly_chart(fig_imp, use_container_width=True)

    # ---------------------------------------------------------------------------
    # Data Leakage Safeguards Overview
    # ---------------------------------------------------------------------------
    st.subheader("🛡️ Data Leakage Safeguards & Methodology")
    
    st.markdown(
        """
        <div style="background-color: #f8f9fa; border-left: 5px solid #28a745; padding: 16px; border-radius: 6px;">
            <h5 style="color: #28a745; margin-top: 0;">Strict Leakage Prevention Framework</h5>
            <ul>
                <li><strong>Target Variable Isolation</strong>: <code>Units_Sold</code> is predicted strictly using historical observations.</li>
                <li><strong>Excluded Contaminated Metrics</strong>: Features such as <code>inventory_to_demand_ratio</code>, <code>days_of_stock</code>, and <code>stockout_risk</code> were explicitly excluded from training because their mathematical formulas directly incorporate the target variable <code>Units_Sold</code>.</li>
                <li><strong>Chronological Shift Before Rolling</strong>: All lag demand (<code>lag_1</code>, <code>lag_7</code>, <code>lag_30</code>) and rolling statistics use <code>shift(1)</code> grouped per <code>Supplier_ID</code> to guarantee no current-period or future observation is accessible at prediction time.</li>
                <li><strong>Chronological Evaluation</strong>: Evaluated using a 80/20 temporal split (Jan-Oct 2024 train set, Oct-Dec 2024 test set).</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True
    )
