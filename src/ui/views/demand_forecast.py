# Demand Forecast View
"""demand_forecast.py

Interactive demand forecasting studio featuring actual vs predicted demand analysis,
dynamic date/supplier/region filtering, and real-time metric evaluations.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.ui.theme import render_kpi_card, format_compact_number

def render(df: pd.DataFrame):
    st.header("📊 Demand Forecast Studio")
    st.caption("Compare machine learning forecast predictions against historical actuals with interactive multi-dimensional filtering.")
    
    if "predicted_Units_Sold" not in df.columns:
        st.warning("Prediction metrics missing in dataset.")
        return

    # ---------------------------------------------------------------------------
    # Filter Bar
    # ---------------------------------------------------------------------------
    st.subheader("🔍 Interactive Filters")
    
    f_col1, f_col2, f_col3 = st.columns(3)
    
    # Ensure Date sorting
    df["Date_dt"] = pd.to_datetime(df["Date"], errors="coerce")
    min_date, max_date = df["Date_dt"].min().date(), df["Date_dt"].max().date()
    
    with f_col1:
        date_range = st.date_input("Date Range", value=[min_date, max_date], min_value=min_date, max_value=max_date)
    with f_col2:
        all_suppliers = sorted(df["Supplier_ID"].dropna().unique())
        selected_suppliers = st.multiselect("Supplier ID", options=all_suppliers, default=[])
    with f_col3:
        all_regions = sorted(df["Region"].dropna().unique()) if "Region" in df.columns else []
        selected_regions = st.multiselect("Region", options=all_regions, default=[])
        
    # Apply Filters
    df_filtered = df.copy()
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        df_filtered = df_filtered[
            (df_filtered["Date_dt"].dt.date >= date_range[0]) & 
            (df_filtered["Date_dt"].dt.date <= date_range[1])
        ]
    if selected_suppliers:
        df_filtered = df_filtered[df_filtered["Supplier_ID"].isin(selected_suppliers)]
    if selected_regions:
        df_filtered = df_filtered[df_filtered["Region"].isin(selected_regions)]
        
    if len(df_filtered) == 0:
        st.error("No records match the selected filters. Please broaden your selection.")
        return

    # ---------------------------------------------------------------------------
    # Dynamic Performance Metrics
    # ---------------------------------------------------------------------------
    y_true = df_filtered["Units_Sold"]
    y_pred = df_filtered["predicted_Units_Sold"]
    
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred) if len(df_filtered) > 1 else 0.0
    total_actual = y_true.sum()
    total_pred = y_pred.sum()
    pct_diff = ((total_pred - total_actual) / (total_actual + 1e-6)) * 100
    
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        render_kpi_card("Filtered Rows", format_compact_number(len(df_filtered)), f"Exact: {len(df_filtered):,}", "#1f77b4")
    with m2:
        render_kpi_card("Filtered MAE", f"{mae:.3f}", "Mean Absolute Error", "#2ca02c")
    with m3:
        render_kpi_card("Filtered RMSE", f"{rmse:.3f}", "Root Mean Squared Error", "#f97316")
    with m4:
        render_kpi_card("Filtered R²", f"{r2:.3f}", "Variance Explained", "#8b5cf6")
    with m5:
        color = "#22c55e" if abs(pct_diff) < 5 else ("#f97316" if abs(pct_diff) < 15 else "#ef4444")
        render_kpi_card("Forecast Variance", f"{pct_diff:+.1f}%", f"Actual vs Pred Total", color)
        
    st.markdown("<div style='margin-bottom: 15px;'></div>", unsafe_allow_html=True)

    # ---------------------------------------------------------------------------
    # Plot 1: Time Series Actual vs Predicted
    # ---------------------------------------------------------------------------
    st.subheader("📈 Time Series: Actual vs Predicted Demand")
    
    df_time = df_filtered.groupby("Date").agg({
        "Units_Sold": "sum",
        "predicted_Units_Sold": "sum"
    }).reset_index()
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_time["Date"], y=df_time["Units_Sold"],
        mode="lines+markers", name="Actual Units Sold",
        line=dict(color="#1f77b4", width=2.5),
        marker=dict(size=4)
    ))
    fig.add_trace(go.Scatter(
        x=df_time["Date"], y=df_time["predicted_Units_Sold"],
        mode="lines+markers", name="Predicted Units Sold",
        line=dict(color="#f97316", width=2.5, dash="dash"),
        marker=dict(size=4)
    ))
    
    fig.update_layout(
        title="Aggregated Daily Demand Forecast Comparison",
        xaxis_title="Date",
        yaxis_title="Units Sold",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1), # Fixed: orientation="h"
        template="plotly_white",
        height=420,
        margin=dict(l=40, r=40, t=50, b=40)
    )
    st.plotly_chart(fig, use_container_width=True)

    # ---------------------------------------------------------------------------
    # Plot 2: Residual Errors & Distribution
    # ---------------------------------------------------------------------------
    c1, c2 = st.columns(2)
    
    with c1:
        st.subheader("🎯 Actual vs Predicted Scatter")
        fig_scatter = px.scatter(
            df_filtered, x="Units_Sold", y="predicted_Units_Sold",
            color="Region" if "Region" in df_filtered.columns else None,
            hover_data=["Date", "Supplier_ID"],
            labels={"Units_Sold": "Actual Demand", "predicted_Units_Sold": "Predicted Demand"},
            opacity=0.6,
        )
        min_v = min(df_filtered["Units_Sold"].min(), df_filtered["predicted_Units_Sold"].min())
        max_v = max(df_filtered["Units_Sold"].max(), df_filtered["predicted_Units_Sold"].max())
        fig_scatter.add_shape(
            type="line", line=dict(dash="dash", color="red", width=1.5),
            x0=min_v, y0=min_v, x1=max_v, y1=max_v
        )
        fig_scatter.update_layout(template="plotly_white", height=350, margin=dict(t=30, b=40, l=40, r=20))
        st.plotly_chart(fig_scatter, use_container_width=True)
        
    with c2:
        st.subheader("📉 Prediction Error Distribution")
        df_filtered["error"] = df_filtered["Units_Sold"] - df_filtered["predicted_Units_Sold"]
        fig_hist = px.histogram(
            df_filtered, x="error", nbins=40,
            title="Residual Error Distribution (Actual - Predicted)",
            color_discrete_sequence=["#06b6d4"]
        )
        fig_hist.add_vline(x=0, line_dash="dash", line_color="red")
        fig_hist.update_layout(template="plotly_white", height=350, xaxis_title="Prediction Error", margin=dict(t=30, b=40, l=40, r=20))
        st.plotly_chart(fig_hist, use_container_width=True)

    # ---------------------------------------------------------------------------
    # Explanatory Table
    # ---------------------------------------------------------------------------
    st.subheader("📋 Sample Forecast Records")
    display_cols = ["Date", "Supplier_ID", "Region", "Units_Sold", "predicted_Units_Sold", "prediction_error"]
    valid_cols = [c for c in display_cols if c in df_filtered.columns]
    st.dataframe(df_filtered[valid_cols].head(100), use_container_width=True)
