# Data Explorer View
"""data_explorer.py

Interactive data table browser enabling multi-dimensional filtering,
search, column selection, and custom dataset downloads.
"""

import streamlit as st
import pandas as pd

def render(df: pd.DataFrame):
    st.header("🔍 Interactive Supply Chain Data Explorer")
    st.caption("Browse, filter, search, and export the processed supply-chain feature and prediction dataset.")
    
    # ---------------------------------------------------------------------------
    # Filter & Search Controls
    # ---------------------------------------------------------------------------
    c1, c2, c3 = st.columns(3)
    
    with c1:
        suppliers = ["All"] + sorted(df["Supplier_ID"].dropna().unique().tolist())
        sel_supp = st.selectbox("Supplier ID", options=suppliers)
    with c2:
        regions = ["All"] + (sorted(df["Region"].dropna().unique().tolist()) if "Region" in df.columns else [])
        sel_reg = st.selectbox("Region", options=regions)
    with c3:
        search_query = st.text_input("Text Search (Supplier/Region)", value="")
        
    df_filtered = df.copy()
    if sel_supp != "All":
        df_filtered = df_filtered[df_filtered["Supplier_ID"] == sel_supp]
    if sel_reg != "All":
        df_filtered = df_filtered[df_filtered["Region"] == sel_reg]
    if search_query:
        mask = df_filtered["Supplier_ID"].astype(str).str.contains(search_query, case=False) | \
               df_filtered["Region"].astype(str).str.contains(search_query, case=False)
        df_filtered = df_filtered[mask]

    # Column Selection
    all_cols = df_filtered.columns.tolist()
    default_cols = [c for c in ["Date", "Supplier_ID", "Region", "Units_Sold", "predicted_Units_Sold", "prediction_error", "Inventory_Level", "Reorder_Point", "Supplier_Lead_Time_Days", "Order_Quantity", "Promotion_Flag"] if c in all_cols]
    
    selected_cols = st.multiselect("Select Display Columns", options=all_cols, default=default_cols)
    if not selected_cols:
        selected_cols = default_cols
        
    st.markdown("---")
    
    st.subheader(f"📊 Dataset Preview ({len(df_filtered):,} matching records)")
    st.dataframe(df_filtered[selected_cols].head(500), use_container_width=True)
    
    # Download Button
    csv_bytes = df_filtered[selected_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Export Filtered Dataset (CSV)",
        data=csv_bytes,
        file_name="filtered_supply_chain_data.csv",
        mime="text/csv"
    )
