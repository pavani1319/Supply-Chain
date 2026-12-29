# UI Theme & Custom Styling Module
"""theme.py

Custom CSS rules and Streamlit UI component helper functions for an
enterprise supply-chain control-tower theme.
"""

import streamlit as st
import pandas as pd

def format_compact_number(val) -> str:
    """Format large numbers cleanly for KPI cards without line wrapping.
    Examples:
        470,521 -> '470.5K'
        4,860,000 -> '4.86M'
        473 -> '473'
    """
    if val is None or pd.isnull(val):
        return "N/A"
    try:
        num = float(val)
    except (ValueError, TypeError):
        return str(val)
        
    abs_val = abs(num)
    if abs_val >= 1_000_000:
        return f"{num / 1_000_000:.2f}M"
    elif abs_val >= 10_000:
        return f"{num / 1_000:.1f}K"
    elif abs_val >= 1_000:
        return f"{num / 1_000:.1f}K"
    elif num.is_integer():
        return f"{int(num):,}"
    else:
        return f"{num:.2f}"

def apply_custom_theme():
    """Apply custom CSS styling for an enterprise control tower UI."""
    st.markdown(
        """
        <style>
        /* Main Container Styling */
        .main .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 96%;
        }
        
        /* Metric Card Container */
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-left: 5px solid #1f77b4;
            border-radius: 8px;
            padding: 14px 18px;
            margin-bottom: 12px;
            box-shadow: 0 2px 5px rgba(0, 0, 0, 0.04);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        
        .kpi-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 10px rgba(0, 0, 0, 0.08);
        }
        
        .kpi-card-title {
            font-size: 0.78rem;
            font-weight: 700;
            color: #64748b;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            margin-bottom: 4px;
        }
        
        .kpi-card-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0f172a;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            margin-bottom: 2px;
        }
        
        .kpi-card-subtitle {
            font-size: 0.75rem;
            color: #475569;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        
        /* Control Tower Banner */
        .control-tower-banner {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            color: #ffffff;
            padding: 16px 24px;
            border-radius: 10px;
            margin-bottom: 20px;
            box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1);
        }
        
        .control-tower-banner h1 {
            color: #ffffff !important;
            margin: 0 0 4px 0 !important;
            font-size: 1.75rem !important;
            font-weight: 700 !important;
        }
        
        .control-tower-banner p {
            color: #94a3b8 !important;
            margin: 0 !important;
            font-size: 0.9rem !important;
        }

        /* Risk Badges */
        .badge-critical {
            background-color: #ef4444;
            color: white;
            padding: 3px 8px;
            border-radius: 12px;
            font-size: 0.75rem;
            font-weight: 600;
        }
        
        .badge-high {
            background-color: #f97316;
            color: white;
            padding: 3px 8px;
            border-radius: 12px;
            font-size: 0.75rem;
            font-weight: 600;
        }
        
        .badge-medium {
            background-color: #eab308;
            color: #1e293b;
            padding: 3px 8px;
            border-radius: 12px;
            font-size: 0.75rem;
            font-weight: 600;
        }
        
        .badge-low {
            background-color: #22c55e;
            color: white;
            padding: 3px 8px;
            border-radius: 12px;
            font-size: 0.75rem;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

def render_kpi_card(title: str, value: str, subtitle: str = "", border_color: str = "#1f77b4"):
    """Render a styled metric KPI card with tooltip support."""
    card_html = f"""
    <div class="kpi-card" style="border-left-color: {border_color};" title="{title}: {value}">
        <div class="kpi-card-title">{title}</div>
        <div class="kpi-card-value">{value}</div>
        <div class="kpi-card-subtitle">{subtitle}</div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)
