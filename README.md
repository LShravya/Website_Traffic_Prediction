
# Website_Traffic_Prediction
=======
# Website Traffic Forecast Dashboard

A lightweight Streamlit dashboard for exploring daily website traffic, comparing time-series forecasts, and exporting predictions.

## Run on Windows

The project works with the Python installation already available on your machine (Python 3.12 is supported). Open PowerShell in this project folder:

```powershell
cd "C:\Users\SHRAVYA\Desktop\website_traffic_prediction\website_traffic_prediction"
python --version
```

Create a virtual environment and install the small set of required packages:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Activation is not required. You can also double-click `run_dashboard.bat`; it creates the environment if needed, installs the requirements and starts the dashboard.

If `python --version` says Python is not found, install Python 3.12 from [python.org](https://www.python.org/downloads/windows/) and select **Add python.exe to PATH** in the installer. Close and reopen PowerShell afterwards.

## Use the dashboard

1. Upload a CSV containing a date column and a numeric daily visitor/traffic column.
2. Select the date and traffic columns in the sidebar.
3. Choose backtest and forecast lengths, then click **Run analysis**.
4. Navigate between Overview, Model comparison, Future forecast and Dataset.

The dashboard combines duplicate dates, fills missing daily values by time interpolation, and requires at least 60 daily observations. Models that cannot be fitted are listed in the page instead of stopping the whole analysis.

## Models and dependencies

The standard setup intentionally avoids TensorFlow so installation is faster and works with Python 3.12. Seasonal-naive, ARIMA and SARIMA are included. An optional LSTM checkbox becomes available when TensorFlow is installed separately. The ensemble is included when both SARIMA and LSTM are available.

Forecasts estimate visitor counts only. Traffic data alone cannot establish conversions, sales, revenue, or the causal effect of marketing.

## Files

- `app.py` — Streamlit interface and navigation.
- `modules/analysis_runner.py` — CSV preparation, backtesting, metrics and future forecasts.
- `requirements.txt` — required lightweight dependencies.
- `analysis_core.py` and `original_notebook_source.txt` — retained original notebook reference; the simplified dashboard does not execute them.