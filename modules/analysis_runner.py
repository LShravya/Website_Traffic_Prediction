"""Data preparation and lightweight time-series forecasting."""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX


SEASON = 7


def prepare_series(frame, date_column, target_column):
    """Create one continuous daily series and report any preparation changes."""
    data = frame[[date_column, target_column]].copy()
    dates = pd.to_datetime(data[date_column], errors="coerce")
    values = pd.to_numeric(
        data[target_column].astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )
    data = pd.DataFrame({"Date": dates, "Visits": values}).dropna(subset=["Date"])
    data = data.dropna(subset=["Visits"])
    if data.empty:
        raise ValueError("No rows have both a valid date and numeric traffic value.")
    if (data["Visits"] < 0).any():
        raise ValueError("Traffic counts cannot be negative.")

    duplicated = int(data["Date"].duplicated().sum())
    series = data.groupby("Date")["Visits"].sum().sort_index()
    series = series.resample("D").sum(min_count=1)
    missing = int(series.isna().sum())
    if missing:
        series = series.interpolate(method="time").ffill().bfill()
    series = series.astype(float)
    series.name = "Visits"

    notes = []
    if duplicated:
        notes.append(f"Merged {duplicated} duplicate-date row(s) by summing their visits.")
    if missing:
        notes.append(f"Filled {missing} missing daily value(s) by time interpolation.")
    if len(series) < 60:
        raise ValueError(
            f"Only {len(series)} daily observations remain. Please provide at least 60 days of data."
        )
    return series, notes


def _seasonal_naive(history, steps):
    cycle = np.asarray(history, dtype=float)[-SEASON:]
    return np.resize(cycle, steps)


def _lstm_forecast(history, steps):
    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.layers import Dense, Input, LSTM

    values = np.asarray(history, dtype=float)
    low, high = float(values.min()), float(values.max())
    if np.isclose(low, high):
        return np.full(steps, low)
    scaled = (values - low) / (high - low)
    window = min(28, max(7, len(values) // 5))
    if len(scaled) <= window + 8:
        raise ValueError("Not enough training observations for the LSTM window.")
    x = np.asarray([scaled[i - window:i] for i in range(window, len(scaled))])
    y = scaled[window:]
    x = x.reshape((x.shape[0], window, 1))

    tf.keras.utils.set_random_seed(42)
    model = Sequential([Input(shape=(window, 1)), LSTM(24), Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    model.fit(
        x,
        y,
        epochs=25,
        batch_size=32,
        validation_split=0.1,
        verbose=0,
        callbacks=[EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)],
    )
    buffer = list(scaled[-window:])
    predictions = []
    for _ in range(steps):
        value = float(model.predict(np.asarray(buffer[-window:]).reshape(1, window, 1), verbose=0)[0, 0])
        predictions.append(value * (high - low) + low)
        buffer.append(value)
    return np.maximum(predictions, 0)


def _forecast_models(history, steps, include_lstm):
    forecasts = {"Naive": _seasonal_naive(history, steps)}
    errors = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            forecasts["ARIMA"] = np.asarray(
                ARIMA(history, order=(1, 1, 1)).fit().forecast(steps),
                dtype=float,
            )
        except Exception as exc:
            errors["ARIMA"] = f"{type(exc).__name__}: {exc}"
        try:
            model = SARIMAX(
                history,
                order=(1, 1, 1),
                seasonal_order=(1, 1, 1, SEASON),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            forecasts["SARIMA"] = np.asarray(
                model.fit(disp=False, maxiter=60).forecast(steps),
                dtype=float,
            )
        except Exception as exc:
            errors["SARIMA"] = f"{type(exc).__name__}: {exc}"
        if include_lstm:
            try:
                forecasts["LSTM"] = _lstm_forecast(history, steps)
            except Exception as exc:
                errors["LSTM"] = f"{type(exc).__name__}: {exc}"

    forecasts = {
        name: np.maximum(values, 0)
        for name, values in forecasts.items()
        if len(values) == steps and np.isfinite(values).all()
    }
    if "SARIMA" in forecasts and "LSTM" in forecasts:
        forecasts["Ensemble"] = (forecasts["SARIMA"] + forecasts["LSTM"]) / 2
    return forecasts, errors


def _metric_row(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = predicted - actual
    denominator = np.abs(actual)
    valid = denominator > 0
    mape = (
        float(np.mean(np.abs(error[valid]) / denominator[valid]) * 100)
        if valid.any()
        else np.nan
    )
    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAPE (%)": mape,
    }


def run_analysis(series, backtest_days, future_days, include_lstm=False):
    """Backtest each available model, select by RMSE, then forecast future dates."""
    max_test_days = len(series) - 35
    if max_test_days < 7:
        raise ValueError("At least 42 daily observations are needed for a backtest.")
    test_days = min(int(backtest_days), max_test_days)
    train = series.iloc[:-test_days]
    actual = series.iloc[-test_days:]

    backtest_predictions, errors = _forecast_models(train, test_days, include_lstm)
    if not backtest_predictions:
        raise RuntimeError("No model produced a valid backtest forecast.")
    backtest = pd.DataFrame({"Actual": actual})
    for name, values in backtest_predictions.items():
        backtest[name] = values

    metrics = pd.DataFrame(
        {name: _metric_row(actual.to_numpy(), backtest[name].to_numpy())
         for name in backtest_predictions}
    ).T.sort_values("RMSE")
    candidates = [name for name in metrics.index if name != "Naive"]
    best = min(candidates, key=lambda name: metrics.loc[name, "RMSE"]) if candidates else "Naive"

    future_predictions, future_errors = _forecast_models(series, int(future_days), include_lstm)
    errors.update({f"Future {name}": message for name, message in future_errors.items()})
    if best not in future_predictions:
        best = "Naive"
    future_index = pd.date_range(
        series.index[-1] + pd.Timedelta(days=1),
        periods=int(future_days),
        freq="D",
    )
    future = pd.DataFrame(
        {f"Forecast_{name}": values for name, values in future_predictions.items()},
        index=future_index,
    )
    future.index.name = "Date"
    future["Predicted_Visits"] = future[f"Forecast_{best}"]

    backtest_error = actual.to_numpy() - backtest[best].to_numpy()
    lower_error, upper_error = np.quantile(backtest_error, [0.05, 0.95])
    future["Lower_90"] = np.maximum(0, future["Predicted_Visits"] + lower_error)
    future["Upper_90"] = np.maximum(future["Lower_90"], future["Predicted_Visits"] + upper_error)
    q25, q75 = series.tail(365).quantile([0.25, 0.75])
    future["Traffic_Level"] = np.select(
        [future["Predicted_Visits"] >= q75, future["Predicted_Visits"] <= q25],
        ["High", "Low"],
        default="Normal",
    )

    return {
        "series": series,
        "backtest": backtest,
        "metrics": metrics,
        "future": future,
        "best": best,
        "model_errors": errors,
    }
