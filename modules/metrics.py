"""Dataset preview and top-level KPI cards."""
import pandas as pd
import streamlit as st


def render_top_metrics(uploaded_file, results=None):
    if results and results.get("series") is not None:
        series, res, best = results["series"], results.get("res"), results.get("best")
        a, b, c, d = st.columns(4)
        a.metric("Daily observations", f"{len(series):,}")
        a.caption(f"{series.index.min():%b %d, %Y} – {series.index.max():%b %d, %Y}")
        b.metric("Average daily traffic", f"{series.mean():,.0f}")
        if res is not None and best in res.index:
            c.metric("Best backtest model", str(best))
            d.metric("Backtest RMSE", f"{res.loc[best, 'RMSE']:,.1f}")
        else:
            c.metric("Best backtest model", "—")
            d.metric("Backtest RMSE", "—")
        return
    if uploaded_file is not None:
        try:
            preview = pd.read_csv(uploaded_file)
            uploaded_file.seek(0)
            numeric = []
            for col in preview.columns:
                vals = pd.to_numeric(preview[col].astype(str).str.replace(",", "").str.strip(), errors="coerce")
                if vals.notna().mean() > .9:
                    numeric.append(col)
            target = "Unique_Visits" if "Unique_Visits" in numeric else (numeric[0] if numeric else None)
            average = pd.to_numeric(preview[target].astype(str).str.replace(",", "").str.strip(), errors="coerce").mean() if target else float("nan")
            a, b, c, d = st.columns(4)
            a.metric("Rows in uploaded data", f"{len(preview):,}")
            b.metric("Traffic measure", target or "Not detected")
            c.metric("Average traffic", f"{average:,.1f}" if pd.notna(average) else "—")
            d.metric("Dataset columns", f"{len(preview.columns)}")
        except Exception as exc:
            st.warning(f"Dataset preview could not be read: {exc}")
    else:
        a, b, c, d = st.columns(4)
        a.metric("Daily observations", "—")
        b.metric("Forecast models", "5")
        c.metric("Backtest design", "12 × 30 days")
        d.metric("Future forecast", "60 days")
