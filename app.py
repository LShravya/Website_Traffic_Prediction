"""Website traffic forecasting dashboard."""
from io import BytesIO

import pandas as pd
import streamlit as st

from modules.analysis_runner import prepare_series, run_analysis


st.set_page_config(
    page_title="Website Traffic Forecast",
    page_icon="📈",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {max-width: 1440px; padding-top: 1.5rem; padding-bottom: 3rem;}
    [data-testid="stSidebar"] {background: #102033;}
    [data-testid="stSidebar"] * {color: #e7eef6;}
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {color: #263449;}
    .hero {padding: 28px 32px; border-radius: 18px; margin-bottom: 22px;
           color: white; background: linear-gradient(115deg,#11233c,#176078 65%,#087e78);}
    .hero h1 {color: white; margin: 0 0 6px; letter-spacing: -.04em;}
    .hero p {color: #dcebf0; margin: 0;}
    div[data-testid="stMetric"] {background: white; border: 1px solid #e5eaf2;
        border-radius: 14px; padding: 14px 16px;}
    </style>
    """,
    unsafe_allow_html=True,
)


def numeric_columns(frame):
    found = []
    for column in frame.columns:
        converted = pd.to_numeric(
            frame[column].astype(str).str.replace(",", "", regex=False).str.strip(),
            errors="coerce",
        )
        if converted.notna().mean() >= 0.8:
            found.append(column)
    return found


def guess_date_column(frame):
    preferred = ("date", "datetime", "timestamp", "time", "day")
    for column in frame.columns:
        if str(column).strip().lower() in preferred:
            parsed = pd.to_datetime(frame[column], errors="coerce")
            if parsed.notna().mean() >= 0.8:
                return column
    for column in frame.columns:
        parsed = pd.to_datetime(frame[column], errors="coerce")
        if parsed.notna().mean() >= 0.8 and parsed.nunique() > 1:
            return column
    return frame.columns[0] if len(frame.columns) else None


def show_overview(result):
    series = result["series"]
    future = result["future"]
    metrics = result["metrics"]
    best = result["best"]

    st.subheader("Traffic at a glance")
    left, right = st.columns(2)
    left.metric("Average daily visits", f"{series.mean():,.0f}")
    right.metric("Historical period", f"{series.index.min():%b %d, %Y} – {series.index.max():%b %d, %Y}")

    st.subheader("Recent traffic and forecast")
    recent = series.tail(120).rename("Observed visits")
    chart = pd.DataFrame({"Observed visits": recent})
    chart = pd.concat([chart, future[["Predicted_Visits"]].rename(
        columns={"Predicted_Visits": "Forecast"}
    )])
    st.line_chart(chart, use_container_width=True)

    by_day = series.groupby(series.index.day_name()).mean()
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    by_day = by_day.reindex(order).dropna()
    first, second = st.columns([1, 1.2])
    with first:
        st.markdown("#### Average visits by weekday")
        st.bar_chart(by_day.rename("Average visits"), use_container_width=True)
    with second:
        st.markdown("#### Backtest model comparison")
        st.dataframe(metrics.round(2), use_container_width=True)
        st.success(f"Best tested model: {best} (lowest RMSE among available forecasting models).")

    busiest = by_day.idxmax() if not by_day.empty else "—"
    quietest = by_day.idxmin() if not by_day.empty else "—"
    st.info(
        f"Historical traffic is highest on **{busiest}** and lowest on **{quietest}**. "
        "Use these as hypotheses for campaign tests and staffing—not as proof of sales impact."
    )


def show_comparison(result):
    st.subheader("Backtest results")
    st.caption("Lower MAE, RMSE and MAPE indicate smaller forecast errors.")
    st.dataframe(result["metrics"].round(3), use_container_width=True)
    st.bar_chart(result["metrics"][["RMSE", "MAE"]], use_container_width=True)
    st.subheader("Predicted versus actual visits")
    st.line_chart(result["backtest"], use_container_width=True)


def show_forecast(result):
    future = result["future"]
    st.subheader(f"Next {len(future)} days")
    st.caption(
        f"Selected model: {result['best']}. The shaded range is an approximate empirical "
        "90% range based on backtest errors; coverage is not guaranteed."
    )
    st.line_chart(future[["Predicted_Visits", "Lower_90", "Upper_90"]], use_container_width=True)
    st.dataframe(future.round(1), use_container_width=True)
    st.download_button(
        "Download forecast CSV",
        data=future.to_csv(index=True).encode("utf-8"),
        file_name="website_traffic_forecast.csv",
        mime="text/csv",
    )


def main():
    st.markdown(
        """
        <div class="hero">
          <h1>Website Traffic Forecast</h1>
          <p>Explore visitor patterns, compare forecasting models, and plan for expected traffic.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.title("Traffic dashboard")
        page = st.radio(
            "Navigation",
            ["Overview", "Model comparison", "Future forecast", "Dataset"],
        )
        st.divider()
        upload = st.file_uploader("Upload a traffic CSV", type=["csv"])

        raw = None
        read_error = None
        if upload is not None:
            try:
                raw = pd.read_csv(BytesIO(upload.getvalue()))
                if raw.empty:
                    read_error = "The uploaded CSV has no rows."
            except Exception as exc:
                read_error = f"Could not read the CSV: {exc}"

        date_column = None
        target_column = None
        horizon = 30
        future_days = 60
        include_lstm = False
        if raw is not None and not raw.empty:
            date_guess = guess_date_column(raw)
            date_options = list(raw.columns)
            date_column = st.selectbox(
                "Date column",
                date_options,
                index=date_options.index(date_guess) if date_guess in date_options else 0,
            )
            numeric = [
                column for column in numeric_columns(raw)
                if column != date_column
            ]
            if numeric:
                default_target = "Unique_Visits" if "Unique_Visits" in numeric else numeric[0]
                target_column = st.selectbox(
                    "Traffic column",
                    numeric,
                    index=numeric.index(default_target),
                )
            else:
                st.error("No numeric traffic column was detected.")
            horizon = st.slider("Backtest days", min_value=7, max_value=60, value=30)
            future_days = st.slider("Forecast days", min_value=7, max_value=90, value=60)
            try:
                import importlib.util
                lstm_available = importlib.util.find_spec("tensorflow") is not None
            except (ImportError, ValueError):
                lstm_available = False
            include_lstm = st.checkbox(
                "Include optional LSTM (TensorFlow)",
                disabled=not lstm_available,
                help="Install TensorFlow separately to enable LSTM. ARIMA and SARIMA work without it.",
            )
            if not lstm_available:
                st.caption("Optional LSTM is off. The baseline, ARIMA and SARIMA run without TensorFlow.")
        if read_error:
            st.error(read_error)

        run = st.button(
            "Run analysis",
            type="primary",
            use_container_width=True,
            disabled=raw is None or raw.empty or target_column is None,
        )

    if run:
        st.session_state.pop("traffic_result", None)
        try:
            series, notes = prepare_series(raw, date_column, target_column)
            with st.spinner("Backtesting models and building the forecast…"):
                result = run_analysis(series, horizon, future_days, include_lstm)
            result["notes"] = notes
            result["source_name"] = upload.name
            st.session_state["traffic_result"] = result
        except Exception as exc:
            st.error(f"Analysis could not be completed: {exc}")

    result = st.session_state.get("traffic_result")
    if result is None:
        st.markdown("### Start with your daily visitor data")
        st.write(
            "Upload a CSV with a date column and a numeric visitor count. "
            "Choose the columns in the sidebar, then run the analysis."
        )
        st.caption("The dashboard does not create sales or revenue estimates from traffic data.")
        return

    st.caption(f"Dataset: {result['source_name']}")
    if result.get("notes"):
        st.warning("Data preparation: " + " ".join(result["notes"]))
    if result.get("model_errors"):
        with st.expander("Models that could not be fitted"):
            for name, message in result["model_errors"].items():
                st.write(f"**{name}:** {message}")

    if page == "Overview":
        show_overview(result)
    elif page == "Model comparison":
        show_comparison(result)
    elif page == "Future forecast":
        show_forecast(result)
    else:
        st.subheader("Prepared daily data")
        st.write(
            f"{len(result['series']):,} days · "
            f"{result['series'].index.min():%Y-%m-%d} to "
            f"{result['series'].index.max():%Y-%m-%d}"
        )
        st.line_chart(result["series"].tail(365), use_container_width=True)
        st.dataframe(result["series"].rename("Visits").to_frame().tail(100), use_container_width=True)
        st.download_button(
            "Download prepared daily data",
            data=result["series"].rename("Visits").to_csv(index=True).encode("utf-8"),
            file_name="prepared_website_traffic.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
