"""Dashboard page names and display metadata."""
PAGE_NAMES = [
    "Overview", "Model comparison", "ARIMA", "SARIMA", "LSTM",
    "Future forecast", "Dataset & downloads",
]
MODEL_INFO = {
    "ARIMA": ("best_arima", "arima_grid", "Forecast_ARIMA",
              "Non-seasonal AutoRegressive Integrated Moving Average."),
    "SARIMA": ("best_sarima", "sarima_grid", "Forecast_SARIMA",
               "ARIMA with weekly seasonal terms."),
    "LSTM": (None, None, "Forecast_LSTM",
             "Sequence-based deep learning model with calendar features."),
}
