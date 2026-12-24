"""Side-by-side model evaluation page."""
import streamlit as st


def render_comparison(tab, results):
    with tab:
        st.subheader("Compare all forecasting approaches")
        res, bt, best = results.get("res"), results.get("bt"), results.get("best")
        if res is not None:
            models = [m for m in ["Naive", "ARIMA", "SARIMA", "LSTM", "Ensemble"] if m in res.index]
            compare = res.loc[models, ["MAE", "RMSE", "MAPE (%)", "sMAPE (%)", "R2", "Bias (+over / -under)"]]
            st.dataframe(compare.round(3), use_container_width=True)
            st.caption("Lower MAE, RMSE, MAPE and sMAPE indicate smaller errors. Higher R² is generally better.")
            st.bar_chart(compare[["MAE", "RMSE"]], use_container_width=True)
            st.bar_chart(compare[["MAPE (%)", "sMAPE (%)"]], use_container_width=True)
            if best:
                st.success(f"Best model in the original evaluation: {best}")
        if bt is not None:
            st.write("Model forecasts against actual traffic")
            columns = [c for c in ["Actual", "Naive", "ARIMA", "SARIMA", "LSTM", "Ensemble"] if c in bt]
            st.line_chart(bt.set_index("Date")[columns], use_container_width=True)
