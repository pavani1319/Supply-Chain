# Risk & Alerts Control View
"""risk_alerts.py

Stockout risk detection engine categorizing inventory items into Critical, High,
Medium, and Low risk severity levels with sortable table views and CSV exports.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from src.ui.theme import render_kpi_card, format_compact_number

def calculate_risk_severity(df: pd.DataFrame) -> pd.DataFrame:
    """Categorize inventory records into risk severity levels."""
    df_risk = df.copy()
    pred_col = "predicted_Units_Sold" if "predicted_Units_Sold" in df_risk.columns else "Units_Sold"
    
    ratio = df_risk["Inventory_Level"] / (df_risk[pred_col] + 1e-6)
    
    conditions = [
        (ratio < 0.5) | (df_risk["Inventory_Level"] == 0),
        ((ratio >= 0.5) & (ratio < 1.0)) | (df_risk["Inventory_Level"] < df_risk["Reorder_Point"]),
        (ratio >= 1.0) & (ratio < 1.5),
        ratio >= 1.5
    ]
    choices = ["Critical", "High", "Medium", "Low"]
    df_risk["Severity"] = np.select(conditions, choices, default="Low")
    df_risk["Risk_Ratio"] = np.round(ratio, 2)
    df_risk["Deficit_Units"] = np.maximum(0, np.round(df_risk[pred_col] - df_risk["Inventory_Level"], 2))
    
    return df_risk

def render(df: pd.DataFrame):
    st.header("🚨 Risk & Alert Control Center")
    st.caption("Automated stockout risk detection categorizing inventory breaches by operational severity.")
    
    df_risk = calculate_risk_severity(df)
    
    # Severity Metrics
    c_crit = (df_risk["Severity"] == "Critical").sum()
    c_high = (df_risk["Severity"] == "High").sum()
    c_med = (df_risk["Severity"] == "Medium").sum()
    c_low = (df_risk["Severity"] == "Low").sum()
    
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Critical Severity", format_compact_number(c_crit), "Stock < 50% demand / Stockout", "#ef4444")
    with m2:
        render_kpi_card("High Severity", format_compact_number(c_high), "Stock < Demand or Below Reorder", "#f97316")
    with m3:
        render_kpi_card("Medium Severity", format_compact_number(c_med), "Stock 100-150% demand", "#eab308")
    with m4:
        render_kpi_card("Low Severity / Healthy", format_compact_number(c_low), "Stock > 150% demand", "#22c55e")
        
    st.markdown("<div style='margin-bottom: 15px;'></div>", unsafe_allow_html=True)
    
    # Filters
    st.subheader("⚙️ Filter Risk Alerts")
    f1, f2, f3 = st.columns(3)
    with f1:
        sel_severity = st.multiselect("Severity Level", options=["Critical", "High", "Medium", "Low"], default=["Critical", "High"])
    with f2:
        suppliers = sorted(df_risk["Supplier_ID"].dropna().unique())
        sel_suppliers = st.multiselect("Filter Supplier", options=suppliers, default=[])
    with f3:
        regions = sorted(df_risk["Region"].dropna().unique()) if "Region" in df_risk.columns else []
        sel_regions = st.multiselect("Filter Region", options=regions, default=[])
        
    df_disp = df_risk.copy()
    if sel_severity:
        df_disp = df_disp[df_disp["Severity"].isin(sel_severity)]
    if sel_suppliers:
        df_disp = df_disp[df_disp["Supplier_ID"].isin(sel_suppliers)]
    if sel_regions:
        df_disp = df_disp[df_disp["Region"].isin(sel_regions)]
        
    # Chart: Risk Count per Supplier
    st.subheader("📊 High-Risk Alert Frequency by Supplier")
    high_risk_df = df_risk[df_risk["Severity"].isin(["Critical", "High"])]
    if len(high_risk_df) > 0:
        supplier_risk_counts = high_risk_df.groupby(["Supplier_ID", "Severity"]).size().reset_index(name="Alert_Count")
        fig_bar = px.bar(
            supplier_risk_counts, x="Supplier_ID", y="Alert_Count", color="Severity",
            color_discrete_map={"Critical": "#ef4444", "High": "#f97316"},
            title="Critical and High Risk Incidents per Supplier",
            barmode="stack"
        )
        fig_bar.update_layout(template="plotly_white", height=350, margin=dict(t=30, b=40, l=40, r=20))
        st.plotly_chart(fig_bar, use_container_width=True)
    else:
        st.info("No Critical or High risk incidents detected in the current dataset.")

    # Sortable Alert Table
    st.subheader("📋 Operational Risk Alert Register")
    pred_col = "predicted_Units_Sold" if "predicted_Units_Sold" in df_disp.columns else "Units_Sold"
    
    cols = ["Date", "Supplier_ID", "Region", "Severity", "Inventory_Level", "Reorder_Point", pred_col, "Deficit_Units", "Risk_Ratio"]
    cols_valid = [c for c in cols if c in df_disp.columns]
    
    df_table = df_disp[cols_valid].sort_values("Deficit_Units", ascending=False)
    st.dataframe(df_table.head(200), use_container_width=True)
    
    # Download Button
    csv_data = df_table.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Filtered Risk Register CSV",
        data=csv_data,
        file_name="supply_chain_risk_alerts.csv",
        mime="text/csv",
    )
