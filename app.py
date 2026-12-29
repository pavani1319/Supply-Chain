# AI Supply Chain Intelligence - Main Streamlit Application
"""app.py

Enterprise-grade AI Supply Chain Intelligence Control Tower Application.
Integrates trained model inference, interactive analytics, inventory risk monitoring,
actionable business decision support, and live CSV data ingestion.
"""

import streamlit as st
import pandas as pd
from src.ui.theme import apply_custom_theme
from src.pipeline.inference import load_dataset, load_trained_model
from src.ui.views import (
    executive_dashboard,
    demand_forecast,
    inventory_intelligence,
    risk_alerts,
    ai_recommendations,
    model_insights,
    data_explorer,
    csv_ingestion,
)

# ---------------------------------------------------------------------------
# Streamlit Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Supply Chain Intelligence",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Apply custom theme & styles
apply_custom_theme()

# Cached Dataset Loader
@st.cache_data(show_spinner="Loading Supply Chain Dataset...")
def get_cached_dataset():
    return load_dataset()

def main():
    # ---------------------------------------------------------------------------
    # Sidebar Navigation & Control Panel
    # ---------------------------------------------------------------------------
    st.sidebar.markdown(
        """
        <div style="text-align: center; padding: 10px 0;">
            <h2 style="color: #1f77b4; margin-bottom: 0;">📦 AI Supply Chain</h2>
            <div style="font-size: 0.85rem; color: #6c757d; font-weight: 600;">INTELLIGENCE CONTROL TOWER</div>
        </div>
        <hr style="margin: 10px 0 20px 0;">
        """,
        unsafe_allow_html=True
    )
    
    navigation_options = [
        "🏢 Executive Dashboard",
        "📊 Demand Forecast Studio",
        "📦 Inventory Intelligence",
        "🚨 Risk & Alert Center",
        "💡 AI Business Recommendations",
        "🧠 Model Governance & Insights",
        "🔍 Interactive Data Explorer",
        "📥 CSV Ingestion & Inference Studio",
    ]
    
    selected_page = st.sidebar.radio("Navigation", options=navigation_options)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        """
        <div style="font-size: 0.8rem; color: #6c757d;">
            <strong>Active Model</strong>: Gradient Boosting<br>
            <strong>MAE</strong>: 5.8055 | <strong>RMSE</strong>: 7.2709<br>
            <strong>Version</strong>: v1.0 (Production)
        </div>
        """,
        unsafe_allow_html=True
    )

    # Load Main Dataset (with error handling)
    try:
        df = get_cached_dataset()
    except Exception as e:
        st.error(f"Error loading supply chain dataset: {e}")
        st.info("If running for the first time, ensure Phase 1–3 data processing scripts have been executed.")
        return

    # ---------------------------------------------------------------------------
    # Page Routing
    # ---------------------------------------------------------------------------
    if selected_page == "🏢 Executive Dashboard":
        executive_dashboard.render(df)
    elif selected_page == "📊 Demand Forecast Studio":
        demand_forecast.render(df)
    elif selected_page == "📦 Inventory Intelligence":
        inventory_intelligence.render(df)
    elif selected_page == "🚨 Risk & Alert Center":
        risk_alerts.render(df)
    elif selected_page == "💡 AI Business Recommendations":
        ai_recommendations.render(df)
    elif selected_page == "🧠 Model Governance & Insights":
        model_insights.render(df)
    elif selected_page == "🔍 Interactive Data Explorer":
        data_explorer.render(df)
    elif selected_page == "📥 CSV Ingestion & Inference Studio":
        csv_ingestion.render()

if __name__ == "__main__":
    main()
