"""Download the generated analysis output archive."""
from pathlib import Path
import streamlit as st


def render_downloads(results):
    output_dir = results.get("OUT")
    if not output_dir:
        return
    archive = Path(output_dir) / "traffic_forecast_results.zip"
    if archive.is_file():
        st.download_button("Download all analysis results (ZIP)", data=archive.read_bytes(),
                           file_name="traffic_forecast_results.zip", mime="application/zip")
