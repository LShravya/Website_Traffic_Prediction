"""Visual styling for the dashboard."""
import streamlit as st


def apply_styles():
    st.markdown("""
    <style>
    .block-container {max-width:1480px; padding-top:1.6rem; padding-bottom:3rem;}
    [data-testid="stSidebar"] {background:#101b2d; border-right:1px solid #24334a;}
    [data-testid="stSidebar"] * {color:#e8eef8;}
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {color:#263449;}
    [data-testid="stSidebar"] [data-testid="stRadio"] label {font-weight:600; padding:.12rem 0;}
    .hero {background:linear-gradient(115deg,#11233c 0%,#174b63 58%,#087e78 100%);
           padding:30px 34px; border-radius:18px; color:white; margin-bottom:22px;
           box-shadow:0 12px 32px rgba(19,54,76,.14);}
    .hero h1 {color:white; font-size:2.15rem; letter-spacing:-.04em; margin:0 0 7px 0;}
    .hero p {color:#dcebf0; margin:0; font-size:1rem;}
    .eyebrow {color:#61c7b5; font-size:.75rem; font-weight:800; letter-spacing:.13em;}
    .welcome-card {background:linear-gradient(135deg,#f1f8f8,#f4f7fc); border:1px solid #dfe9ed;
                   border-radius:18px; padding:32px; margin:22px 0;}
    .welcome-card h2 {color:#172b43; font-size:1.8rem; letter-spacing:-.03em; margin:.6rem 0;}
    .welcome-card p {max-width:850px; color:#526579; font-size:1.02rem; line-height:1.7;}
    div[data-testid="stMetric"] {background:#fff; border:1px solid #e5eaf2; border-radius:14px;
        padding:15px 17px; box-shadow:0 3px 12px rgba(20,40,80,.045);}
    div[data-testid="stMetricLabel"] {color:#62748a;}
    h1,h2,h3 {color:#1e3047;}
    [data-testid="stDataFrame"] {border:1px solid #e6ebf2; border-radius:12px;}
    </style>
    """, unsafe_allow_html=True)
