"""Overview page with headline statistics and model summary."""
import pandas as pd
import streamlit as st


def render_overview(tab, results):
    with tab:
        st.caption("A quick read on visitor patterns, forecast quality and planning opportunities.")
        series, res, future = results.get("series"), results.get("res"), results.get("fc")
        if series is None:
            st.info("Run the analysis to see your traffic overview.")
            return

        st.subheader("Traffic trend")
        history = series.iloc[-180:].rename("Observed traffic")
        trend = pd.DataFrame({"Observed traffic": history})
        if future is not None and "Predicted_Visits" in future:
            forecast = future["Predicted_Visits"].rename("Forecast")
            trend = pd.concat([trend, pd.DataFrame({"Forecast": forecast})])
        st.line_chart(trend, use_container_width=True)

        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        weekday = series.groupby(series.index.day_name()).mean().reindex(day_order).dropna()
        left, right = st.columns([1.1, 1])
        with left:
            st.markdown("#### Average traffic by weekday")
            st.bar_chart(weekday.rename("Average visits"), use_container_width=True)
        with right:
            st.markdown("#### Model performance")
            if res is not None:
                models = [m for m in ["Naive", "ARIMA", "SARIMA", "LSTM", "Ensemble"] if m in res.index]
                st.dataframe(
                    res.loc[models, ["MAE", "RMSE", "MAPE (%)", "R2"]].round(2),
                    use_container_width=True,
                )
                best = results.get("best")
                if best:
                    st.success(f"{best} had the lowest RMSE among the forecast models in this backtest.")

        st.markdown("#### Planning notes")
        if not weekday.empty:
            busiest, quietest = weekday.idxmax(), weekday.idxmin()
            st.write(
                f"Historically, **{busiest}** averages the most visitors and **{quietest}** the fewest. "
                "Use these patterns to choose when to test campaigns or schedule operational changes."
            )
        st.info(
            "Traffic patterns can guide experiments and capacity planning; they do not establish that "
            "discounts, promotions or advertising will increase conversions or revenue."
        )
