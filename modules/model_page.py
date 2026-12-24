"""Individual ARIMA, SARIMA and LSTM result pages."""
import streamlit as st


def render_model_page(tab, model, results, metadata):
    order_key, grid_key, forecast_col, description = metadata
    res, bt, fc = results.get("res"), results.get("bt"), results.get("fc")
    with tab:
        st.subheader(f"{model} prediction")
        st.caption(description)
        if res is not None and model in res.index:
            row = res.loc[model]
            a, b, c, d = st.columns(4)
            a.metric("MAE", f"{row['MAE']:,.2f}")
            b.metric("RMSE", f"{row['RMSE']:,.2f}")
            c.metric("MAPE", f"{row['MAPE (%)']:.2f}%")
            d.metric("R²", f"{row['R2']:.3f}")
        if order_key and order_key in results:
            st.write("Selected model parameters")
            st.code(str(results[order_key]))
        if grid_key and results.get(grid_key) is not None:
            st.write("Original model tuning results (ranked by AIC)")
            st.dataframe(results[grid_key].head(10), use_container_width=True)
        if bt is not None:
            st.write("Backtest: actual traffic vs this model's predictions")
            chart = bt.set_index("Date")[["Actual", model]].rename(columns={"Actual": "Actual visits", model: f"{model} prediction"})
            st.line_chart(chart, use_container_width=True)
        if fc is not None and forecast_col in fc:
            st.write("Future traffic prediction")
            st.line_chart(fc[[forecast_col]].rename(columns={forecast_col: "Predicted visits"}), use_container_width=True)
            st.dataframe(fc[[forecast_col]].rename(columns={forecast_col: "Predicted visits"}).head(30), use_container_width=True)
