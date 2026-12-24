"""Future forecast results page."""
import streamlit as st


def render_forecast(tab, results):
    with tab:
        st.subheader("Future website traffic forecast")
        fc, best = results.get("fc"), results.get("best")
        if fc is not None:
            st.caption(f"Best model selected by the original evaluation: {best}")
            columns = [c for c in ["Forecast_ARIMA", "Forecast_SARIMA", "Forecast_LSTM", "Forecast_Ensemble"] if c in fc.columns]
            st.line_chart(fc[columns], use_container_width=True)
            if "Predicted_Visits" in fc and {"Lower_90", "Upper_90"}.issubset(fc.columns):
                st.markdown("#### Selected forecast and approximate 90% range")
                st.line_chart(fc[["Predicted_Visits", "Lower_90", "Upper_90"]], use_container_width=True)
            st.dataframe(fc.reset_index().head(60), use_container_width=True)
