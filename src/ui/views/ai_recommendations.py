# AI Business Recommendations View
"""ai_recommendations.py

Generates actionable business decisions and replenishment recommendations
derived from machine learning demand forecasts and inventory buffer analysis.
"""

import streamlit as st
import pandas as pd
import numpy as np

def generate_recommendations(df: pd.DataFrame) -> pd.DataFrame:
    """Derive concrete supply chain action recommendations from real data."""
    pred_col = "predicted_Units_Sold" if "predicted_Units_Sold" in df.columns else "Units_Sold"
    
    recs = []
    for row in df.itertuples():
        inv = getattr(row, "Inventory_Level", 0)
        reorder = getattr(row, "Reorder_Point", 0)
        pred_demand = getattr(row, pred_col, 0)
        supplier = getattr(row, "Supplier_ID", "Unknown")
        date_str = getattr(row, "Date", "")
        region = getattr(row, "Region", "")
        lead_time = getattr(row, "Supplier_Lead_Time_Days", 0)
        lead_time_mean = getattr(row, "rolling_14_supplier_lead_time_mean", lead_time)
        
        # Rule 1: Stockout Risk / Replenishment Needed
        if inv < pred_demand:
            deficit = int(np.ceil(pred_demand - inv))
            rec_qty = max(deficit, getattr(row, "Order_Quantity", deficit))
            recs.append({
                "Date": date_str,
                "Supplier_ID": supplier,
                "Region": region,
                "Priority": "🔴 URGENT REPLENISHMENT",
                "Category": "Stockout Risk",
                "Observation": f"Inventory ({inv} units) is below predicted demand ({int(pred_demand)} units). Deficit: {deficit} units.",
                "Action_Recommendation": f"Initiate urgent purchase order of at least {rec_qty} units with Supplier {supplier}.",
            })
        # Rule 2: Below Reorder Point
        elif inv < reorder:
            recs.append({
                "Date": date_str,
                "Supplier_ID": supplier,
                "Region": region,
                "Priority": "🟠 REORDER WARNING",
                "Category": "Buffer Breach",
                "Observation": f"Inventory ({inv} units) breached Safety Reorder Point ({reorder} units).",
                "Action_Recommendation": f"Schedule standard reorder of {getattr(row, 'Order_Quantity', 100)} units to maintain buffer.",
            })
        # Rule 3: Excess Inventory / Holding Cost Risk
        elif inv > 2.5 * pred_demand and inv > 300:
            excess = int(inv - (2.5 * pred_demand))
            recs.append({
                "Date": date_str,
                "Supplier_ID": supplier,
                "Region": region,
                "Priority": "🟢 COST OPTIMIZATION",
                "Category": "Excess Stock",
                "Observation": f"Inventory ({inv} units) exceeds 250% of predicted demand ({int(pred_demand)} units). Excess: {excess} units.",
                "Action_Recommendation": "Halt new purchase orders. Consider cross-region inventory rebalancing.",
            })
        # Rule 4: Supplier Lead-Time Delay Risk
        if pd.notnull(lead_time_mean) and lead_time > (lead_time_mean + 3):
            recs.append({
                "Date": date_str,
                "Supplier_ID": supplier,
                "Region": region,
                "Priority": "🟠 LEAD TIME DELAY",
                "Category": "Supplier Performance",
                "Observation": f"Current lead time ({lead_time} days) exceeds 14-day average ({lead_time_mean:.1f} days) by over 3 days.",
                "Action_Recommendation": f"Review SLA with Supplier {supplier} and increase safety stock buffer by 15%.",
            })
            
    df_recs = pd.DataFrame(recs)
    return df_recs

def render(df: pd.DataFrame):
    st.header("💡 AI Business Decision & Action Engine")
    st.caption("Converts demand model predictions and inventory buffer thresholds into actionable business decisions.")
    
    with st.spinner("Analyzing inventory positions and demand forecasts..."):
        df_recs = generate_recommendations(df)
        
    if len(df_recs) == 0:
        st.success("No critical supply chain risks or excess inventory alerts detected.")
        return

    # Filter Controls
    c1, c2 = st.columns(2)
    with c1:
        priority_list = list(df_recs["Priority"].unique())
        sel_priority = st.multiselect("Filter by Action Priority", options=priority_list, default=priority_list)
    with c2:
        suppliers = list(df_recs["Supplier_ID"].unique())
        sel_supplier = st.multiselect("Filter by Supplier", options=suppliers, default=[])
        
    df_disp = df_recs.copy()
    if sel_priority:
        df_disp = df_disp[df_disp["Priority"].isin(sel_priority)]
    if sel_supplier:
        df_disp = df_disp[df_disp["Supplier_ID"].isin(sel_supplier)]
        
    # Summary Counters
    urgent_cnt = (df_recs["Priority"] == "🔴 URGENT REPLENISHMENT").sum()
    reorder_cnt = (df_recs["Priority"] == "🟠 REORDER WARNING").sum()
    excess_cnt = (df_recs["Priority"] == "🟢 COST OPTIMIZATION").sum()
    
    st.info(f"Generated **{len(df_recs):,} total recommendations**: {urgent_cnt:,} Urgent Replenishments | {reorder_cnt:,} Reorder Warnings | {excess_cnt:,} Cost Optimization Opportunities.")
    
    # Recommendation Cards
    st.subheader("📌 Key Action Items")
    
    for row in df_disp.head(30).itertuples():
        priority = getattr(row, "Priority")
        badge_color = "#d62728" if "URGENT" in priority else ("#ff7f0e" if "WARNING" in priority else "#2ca02c")
        
        st.markdown(
            f"""
            <div style="background: #f8f9fa; border-left: 5px solid {badge_color}; padding: 14px 18px; border-radius: 6px; margin-bottom: 12px;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span style="font-weight: 700; color: {badge_color};">{priority}</span>
                    <span style="font-size: 0.85rem; color: #6c757d;">Supplier: {getattr(row, 'Supplier_ID')} | Region: {getattr(row, 'Region')} | Date: {getattr(row, 'Date')}</span>
                </div>
                <div style="margin-top: 6px; font-size: 0.95rem; color: #333;"><strong>Observation:</strong> {getattr(row, 'Observation')}</div>
                <div style="margin-top: 4px; font-size: 0.95rem; color: #0d47a1;"><strong>Recommended Action:</strong> {getattr(row, 'Action_Recommendation')}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        
    st.markdown("---")
    
    # Download Report Button
    st.subheader("📥 Export Actionable Decision Report")
    csv_bytes = df_disp.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download AI Supply Chain Action Report (CSV)",
        data=csv_bytes,
        file_name="ai_supply_chain_recommendations.csv",
        mime="text/csv"
    )
