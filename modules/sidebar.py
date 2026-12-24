"""Sidebar navigation, dataset upload and analysis controls."""
import streamlit as st
from modules.config import PAGE_NAMES


def render_sidebar():
    with st.sidebar:
        st.markdown("## Traffic insights")
        st.caption("Forecasting workspace")
        st.markdown("#### Navigation")
        selected_page = st.radio(
            "Dashboard sections",
            PAGE_NAMES,
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown("#### Your data")
        uploaded_file = st.file_uploader("Upload daily website traffic CSV", type=["csv"], key="traffic")
        st.caption("Use a daily dataset with a date column and a numeric visitor or traffic measure.")
        run = st.button("Run forecasting analysis", type="primary", use_container_width=True)
        st.caption("The original workflow runs 12 rolling 30-day test folds and forecasts 60 days ahead.")
    return uploaded_file, run, selected_page
