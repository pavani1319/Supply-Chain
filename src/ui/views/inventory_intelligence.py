# Inventory Intelligence View
"""inventory_intelligence.py

Analyzes inventory health, reorder point breaches, days of stock, and stockout risk.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.ui.theme import render_kpi_card, format_compact_number

def render(df: pd.DataFrame):
    st.header("📦 Inventory Intelligence & Stock Health")
    st.caption("Evaluate current inventory buffer against predicted demand, reorder thresholds, and days of stock.")
    
    pred_col = "predicted_Units_Sold" if "predicted_Units_Sold" in df.columns else "Units_Sold"

    # Calculate metrics
    df["days_of_stock_calc"] = df["Inventory_Level"] / (df["lag_1_units_sold"].fillna(1) + 1e-6)
    reorder_breaches = (df["Inventory_Level"] < df["Reorder_Point"]).sum()
    stockout_risk_count = (df["Inventory_Level"] < df[pred_col]).sum()
    overstock_count = (df["Inventory_Level"] > 3 * df[pred_col]).sum()
    avg_days_stock = df["days_of_stock_calc"].clip(0, 90).mean()
    
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Below Reorder Point", format_compact_number(reorder_breaches), f"Exact: {reorder_breaches:,}", "#f97316")
    with k2:
        render_kpi_card("Stockout Risk Items", format_compact_number(stockout_risk_count), f"Inventory < Demand", "#ef4444")
    with k3:
        render_kpi_card("Overstock Items", format_compact_number(overstock_count), f"Inventory > 3x Demand", "#1f77b4")
    with k4:
        render_kpi_card("Avg Days of Stock", f"{avg_days_stock:.1f} days", "Based on demand velocity", "#22c55e")
        
    st.markdown("<div style='margin-bottom: 15px;'></div>", unsafe_allow_html=True)
    
    # ---------------------------------------------------------------------------
    # Plot 1: Inventory vs Reorder Point vs Predicted Demand
    # ---------------------------------------------------------------------------
    st.subheader("📊 Inventory Level vs Reorder Point per Supplier")
    
    df_supplier_inv = df.groupby("Supplier_ID").agg({
        "Inventory_Level": "mean",
        "Reorder_Point": "mean",
        pred_col: "mean",
    }).reset_index()
    
    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(
        x=df_supplier_inv["Supplier_ID"], y=df_supplier_inv["Inventory_Level"],
        name="Avg Inventory Level", marker_color="#1f77b4"
    ))
    fig_bar.add_trace(go.Bar(
        x=df_supplier_inv["Supplier_ID"], y=df_supplier_inv["Reorder_Point"],
        name="Avg Reorder Point", marker_color="#f97316"
    ))
    fig_bar.add_trace(go.Bar(
        x=df_supplier_inv["Supplier_ID"], y=df_supplier_inv[pred_col],
        name="Avg Forecasted Demand", marker_color="#22c55e"
    ))
    
    fig_bar.update_layout(
        title="Supplier Inventory, Reorder Threshold, and Predicted Demand Comparison",
        barmode="group",
        xaxis_title="Supplier ID",
        yaxis_title="Units",
        template="plotly_white",
        height=400,
        margin=dict(l=40, r=40, t=50, b=40)
    )
    st.plotly_chart(fig_bar, use_container_width=True)
    
    # ---------------------------------------------------------------------------
    # Plot 2: Days of Stock Distribution & Stock Health Categories
    # ---------------------------------------------------------------------------
    c1, c2 = st.columns(2)
    
    with c1:
        st.subheader("⏳ Days of Stock Coverage Distribution")
        fig_hist = px.histogram(
            df[df["days_of_stock_calc"] < 60], x="days_of_stock_calc",
            nbins=30, color_discrete_sequence=["#06b6d4"],
            title="Distribution of Estimated Days of Stock",
            labels={"days_of_stock_calc": "Days of Stock"}
        )
        fig_hist.add_vline(x=7, line_dash="dash", line_color="red", annotation_text="7-day Buffer")
        fig_hist.update_layout(template="plotly_white", height=350, margin=dict(t=30, b=40, l=40, r=20))
        st.plotly_chart(fig_hist, use_container_width=True)
        
    with c2:
        st.subheader("🏥 Inventory Health Matrix")
        
        # Categorize health
        conditions = [
            df["Inventory_Level"] < df["Reorder_Point"],
            (df["Inventory_Level"] >= df["Reorder_Point"]) & (df["Inventory_Level"] <= 2 * df[pred_col]),
            df["Inventory_Level"] > 2 * df[pred_col]
        ]
        choices = ["Understocked / Reorder Needed", "Balanced / Optimal", "Excess / Overstocked"]
        df["Health_Status"] = np.select(conditions, choices, default="Balanced / Optimal")
        
        health_counts = df["Health_Status"].value_counts().reset_index()
        health_counts.columns = ["Health_Status", "Count"]
        
        fig_pie = px.pie(
            health_counts, values="Count", names="Health_Status",
            hole=0.4,
            color="Health_Status",
            color_discrete_map={
                "Understocked / Reorder Needed": "#ef4444",
                "Balanced / Optimal": "#22c55e",
                "Excess / Overstocked": "#f97316"
            }
        )
        fig_pie.update_layout(template="plotly_white", height=350, margin=dict(t=30, b=20, l=0, r=0))
        st.plotly_chart(fig_pie, use_container_width=True)

    # ---------------------------------------------------------------------------
    # Detailed Stock Table
    # ---------------------------------------------------------------------------
    st.subheader("📋 Low Stock & Reorder Trigger Table")
    reorder_df = df[df["Inventory_Level"] <= df["Reorder_Point"]].sort_values("Inventory_Level")
    st.dataframe(
        reorder_df[["Date", "Supplier_ID", "Region", "Inventory_Level", "Reorder_Point", pred_col, "days_of_stock_calc"]].head(50),
        use_container_width=True
    )
