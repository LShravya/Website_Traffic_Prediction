"""Original and cleaned dataset view."""
import streamlit as st


def render_dataset(tab, results):
    with tab:
        st.subheader("Dataset used by the original analysis")
        df, series = results.get("df"), results.get("series")
        if df is not None:
            st.write(f"Rows: {len(df):,} · Columns: {len(df.columns)}")
            st.dataframe(df.head(20), use_container_width=True)
        if series is not None:
            st.subheader("Cleaned traffic time series")
            st.line_chart(series, use_container_width=True)
