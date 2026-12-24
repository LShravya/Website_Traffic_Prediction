"""Dashboard title banner."""
import streamlit as st


def render_header():
    st.markdown("""
    <div class="hero">
      <h1>📈 Website Traffic Prediction Dashboard</h1>
      <p>ARIMA · SARIMA · LSTM | Historical analysis · Model performance · Future traffic forecast</p>
    </div>
    """, unsafe_allow_html=True)
