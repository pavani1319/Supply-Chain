# CSV Ingestion & Inference Studio View
"""csv_ingestion.py

Allows users to upload compatible raw supply chain CSV datasets, validates schema
requirements, runs on-the-fly feature engineering, generates ML demand predictions,
and enables prediction downloads.
"""

import streamlit as st
import pandas as pd
import numpy as np
from src.pipeline.inference import (
    REQUIRED_RAW_COLUMNS,
    validate_raw_csv,
    transform_raw_to_features,
    predict_demand,
    load_trained_model,
)

def render():
    st.header("📥 CSV Ingestion & Real-Time Inference Studio")
    st.caption("Upload new raw supply chain CSV datasets to validate schema, run feature engineering, and generate ML predictions.")
    
    st.markdown(
        """
        <div style="background-color: #eef7ff; border-left: 5px solid #1f77b4; padding: 14px 18px; border-radius: 6px; margin-bottom: 20px;">
            <strong style="color: #0d47a1;">Dataset Schema Requirements:</strong><br>
            Uploaded CSV files must contain the following mandatory raw columns:<br>
            <code>Date</code>, <code>Supplier_ID</code>, <code>Region</code>, <code>Units_Sold</code>, 
            <code>Inventory_Level</code>, <code>Supplier_Lead_Time_Days</code>, <code>Reorder_Point</code>, 
            <code>Order_Quantity</code>, <code>Unit_Cost</code>, <code>Unit_Price</code>, <code>Promotion_Flag</code>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    uploaded_file = st.file_uploader("Choose a supply chain CSV file", type=["csv"])
    
    if uploaded_file is None:
        st.info("Please upload a CSV file to begin live inference.")
        return

    try:
        df_raw = pd.read_csv(uploaded_file)
        st.success(f"Successfully loaded file: **{uploaded_file.name}** ({len(df_raw):,} rows, {len(df_raw.columns)} columns)")
    except Exception as e:
        st.error(f"Error reading uploaded CSV file: {e}")
        return

    # Schema Validation
    is_valid, missing_cols = validate_raw_csv(df_raw)
    
    if not is_valid:
        st.error(f"❌ **Schema Validation Failed!** Missing mandatory columns: `{missing_cols}`")
        st.markdown("**Your uploaded CSV columns:**")
        st.write(list(df_raw.columns))
        return

    st.success("✅ **Schema Validation Passed!** All required raw columns are present.")
    
    if st.button("🚀 Run Live Feature Engineering & Prediction Pipeline"):
        with st.spinner("Transforming raw data into 30 model features and executing Gradient Boosting model inference..."):
            try:
                # 1. Feature Engineering
                df_features = transform_raw_to_features(df_raw)
                
                # 2. Model Inference
                model = load_trained_model()
                df_predictions = predict_demand(df_features, model)
                
                st.session_state["uploaded_predictions"] = df_predictions
                st.success(f"🎉 **Inference Completed Successfully!** Generated predictions for {len(df_predictions):,} rows.")
            except Exception as e:
                st.error(f"Error during feature transformation or model inference: {e}")
                return

    # Display Results if Available
    if "uploaded_predictions" in st.session_state:
        df_pred = st.session_state["uploaded_predictions"]
        
        st.markdown("---")
        st.subheader("📊 Inferred Predictions Preview")
        
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Total Rows Predicted", f"{len(df_pred):,}")
        with c2:
            st.metric("Total Forecast Demand", f"{int(df_pred['predicted_Units_Sold'].sum()):,}")
        with c3:
            if "prediction_error" in df_pred.columns:
                mae = np.abs(df_pred["prediction_error"]).mean()
                st.metric("Inference MAE", f"{mae:.3f}")
                
        disp_cols = ["Date", "Supplier_ID", "Region", "Units_Sold", "predicted_Units_Sold", "prediction_error", "Inventory_Level", "Reorder_Point"]
        valid_cols = [c for c in disp_cols if c in df_pred.columns]
        
        st.dataframe(df_pred[valid_cols].head(200), use_container_width=True)
        
        # Download Prediction CSV
        csv_bytes = df_pred.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Inference Predictions CSV",
            data=csv_bytes,
            file_name="new_supply_chain_predictions.csv",
            mime="text/csv"
        )
