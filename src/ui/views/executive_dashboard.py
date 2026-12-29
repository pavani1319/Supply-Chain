# Executive Dashboard View
"""executive_dashboard.py

Displays high-level executive KPIs, supply-chain control-tower summary statistics,
and macro demand vs inventory trends.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.ui.theme import render_kpi_card, format_compact_number

def render(df: pd.DataFrame):
    # Executive Hero Banner
    st.markdown(
        """
        <div class="control-tower-banner">
            <h1>🏢 Executive Supply Chain Control Tower</h1>
            <p>Real-time operational command center • AI-powered demand forecasting • Stockout risk intelligence</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # ---------------------------------------------------------------------------
    # KPI Metrics Calculation
    # ---------------------------------------------------------------------------
    total_records = len(df)
    pred_col = "predicted_Units_Sold" if "predicted_Units_Sold" in df.columns else "Units_Sold"
    total_forecast_demand = df[pred_col].sum()
    avg_inventory = df["Inventory_Level"].mean()
    active_suppliers = df["Supplier_ID"].nunique()
    
    # High stockout risk items: Inventory_Level < predicted_Units_Sold
    high_risk_count = (df["Inventory_Level"] < df[pred_col]).sum()
    high_risk_pct = (high_risk_count / total_records) * 100
    
    # Render Compact KPI Cards (Task 4 requirement: 470.5K / 4.86M formatting)
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        render_kpi_card("Total Records", format_compact_number(total_records), f"Exact: {total_records:,}", "#1f77b4")
    with col2:
        render_kpi_card("Forecasted Demand", format_compact_number(total_forecast_demand), f"Exact: {int(total_forecast_demand):,}", "#2ca02c")
    with col3:
        render_kpi_card("Avg Inventory Level", format_compact_number(avg_inventory), f"Exact: {int(avg_inventory):,}", "#06b6d4")
    with col4:
        render_kpi_card("Active Suppliers", format_compact_number(active_suppliers), f"Partner network", "#8b5cf6")
    with col5:
        render_kpi_card("Stockout Risk Items", format_compact_number(high_risk_count), f"{high_risk_pct:.1f}% of total items", "#ef4444")
        
    st.markdown("<div style='margin-bottom: 15px;'></div>", unsafe_allow_html=True)
    
    # Active Model Information Card
    st.markdown(
        """
        <div style="background-color: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 6px; padding: 10px 16px; margin-bottom: 20px; font-size: 0.88rem; color: #334155;">
            <strong>🤖 Active Intelligence Engine</strong>: <code>Gradient Boosting Regressor</code> &nbsp;|&nbsp; 
            <strong>Test Set RMSE</strong>: <code>7.2709</code> &nbsp;|&nbsp; 
            <strong>Test Set MAE</strong>: <code>5.8055</code> &nbsp;|&nbsp; 
            <strong>Leakage Prevention</strong>: <code>Shifted Lag/Rolling History</code>
        </div>
        """,
        unsafe_allow_html=True
    )

    # ---------------------------------------------------------------------------
    # Charts Section 1: Time Series Demand vs Inventory
    # ---------------------------------------------------------------------------
    st.subheader("📈 Macro Demand & Inventory Velocity")
    
    df_daily = df.groupby("Date").agg({
        "Units_Sold": "sum",
        pred_col: "sum",
        "Inventory_Level": "mean",
    }).reset_index()
    
    fig_daily = go.Figure()
    fig_daily.add_trace(go.Scatter(
        x=df_daily["Date"], y=df_daily["Units_Sold"],
        mode="lines", name="Actual Demand", line=dict(color="#1f77b4", width=2)
    ))
    fig_daily.add_trace(go.Scatter(
        x=df_daily["Date"], y=df_daily[pred_col],
        mode="lines", name="Forecasted Demand", line=dict(color="#f97316", width=2, dash="dash")
    ))
    fig_daily.add_trace(go.Scatter(
        x=df_daily["Date"], y=df_daily["Inventory_Level"],
        mode="lines", name="Avg Inventory Level", line=dict(color="#22c55e", width=1.5), yaxis="y2"
    ))
    
    fig_daily.update_layout(
        title="Daily Total Demand vs Inventory Level Over Time",
        xaxis=dict(title="Date"),
        yaxis=dict(title="Units Demand"),
        yaxis2=dict(title="Avg Inventory Level", overlaying="y", side="right"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1), # Fixed: orientation="h"
        template="plotly_white",
        height=400,
        margin=dict(l=40, r=40, t=50, b=40)
    )
    st.plotly_chart(fig_daily, use_container_width=True)
    
    # ---------------------------------------------------------------------------
    # Charts Section 2: Risk Breakdown & Regional Distribution
    # ---------------------------------------------------------------------------
    c1, c2 = st.columns(2)
    
    with c1:
        st.subheader("⚠️ Stockout Risk Severity Breakdown")
        
        # Define risk level categories
        df["_risk_ratio"] = df["Inventory_Level"] / (df[pred_col] + 1e-6)
        conditions = [
            df["_risk_ratio"] < 0.5,
            (df["_risk_ratio"] >= 0.5) & (df["_risk_ratio"] < 1.0),
            (df["_risk_ratio"] >= 1.0) & (df["_risk_ratio"] < 1.5),
            df["_risk_ratio"] >= 1.5
        ]
        labels = ["Critical (<50% demand)", "High (50-100% demand)", "Medium (100-150% demand)", "Low / Healthy (>150%)"]
        df["Risk_Category"] = np.select(conditions, labels, default="Low / Healthy (>150%)")
        
        risk_counts = df["Risk_Category"].value_counts().reset_index()
        risk_counts.columns = ["Risk_Category", "Count"]
        
        fig_donut = px.pie(
            risk_counts, values="Count", names="Risk_Category",
            hole=0.45,
            color="Risk_Category",
            color_discrete_map={
                "Critical (<50% demand)": "#ef4444",
                "High (50-100% demand)": "#f97316",
                "Medium (100-150% demand)": "#eab308",
                "Low / Healthy (>150%)": "#22c55e",
            },
        )
        fig_donut.update_layout(template="plotly_white", height=340, margin=dict(t=30, b=0, l=0, r=0))
        st.plotly_chart(fig_donut, use_container_width=True)
        
    with c2:
        st.subheader("🌐 Region Demand & Lead-Time Performance")
        
        df_region = df.groupby("Region").agg({
            pred_col: "sum",
            "Supplier_Lead_Time_Days": "mean",
            "Inventory_Level": "mean",
        }).reset_index()
        
        fig_region = px.bar(
            df_region, x="Region", y=pred_col,
            color="Supplier_Lead_Time_Days",
            color_continuous_scale="Viridis",
            labels={pred_col: "Total Demand (Units)", "Supplier_Lead_Time_Days": "Avg Lead Time (Days)"},
            title="Total Demand by Region (Colored by Avg Lead Time)",
        )
        fig_region.update_layout(template="plotly_white", height=340, margin=dict(t=30, b=40, l=40, r=20))
        st.plotly_chart(fig_region, use_container_width=True)
