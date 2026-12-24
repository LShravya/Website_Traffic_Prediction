# =====================================================================================
#  TIME SERIES ANALYSIS FOR WEBSITE TRAFFIC PREDICTION - SINGLE CELL (FINAL)
#  Models : Seasonal-Naive (baseline), ARIMA, SARIMA, LSTM, Ensemble
#  Test   : Walk-forward backtesting (12 folds x 30 days = 360 test days)
#  Output : Explanations, tables, original and additional figures (shown only, no PNG files),
#           ONE master CSV + detailed CSVs + text summary (zipped, auto-download)
# =====================================================================================

# ============================== CONFIGURATION (edit here) ==============================
DATASET_SLUG    = "bobnau/daily-website-visitors"
TARGET_COL      = None      # None = auto-detect (prefers 'Unique_Visits'); or e.g. "Page_Loads"
HORIZON         = 30        # days predicted per backtest fold
N_FOLDS         = 12        # backtest folds -> test period = HORIZON * N_FOLDS days
FUTURE_DAYS     = 60        # days to forecast into the future
SEASON          = 7         # weekly seasonality
WINDOW          = 56        # LSTM look-back days
N_SEEDS         = 3         # LSTMs trained and averaged
EPOCHS          = 150       # max epochs (early stopping stops sooner)
# ---- Real business outcomes only; never project sales from unrelated retailer data ----
# ---- Independent campaign validation (real data, no synthetic fallback) ----
HILLSTROM_CSV_PATH = HILLSTROM_UPLOAD_PATH  # optional authentic Hillstrom CSV uploaded in the website
POLICY_TRIAL_CSV_PATH = POLICY_UPLOAD_PATH  # optional same-website randomized policy trial CSV uploaded in the website
POLICY_TRIAL_RANDOMIZED = POLICY_TRIAL_RANDOMIZED_INPUT  # enabled only by explicit website checkbox
POLICY_TRIAL_CURRENCY = "USD"  # set to actual currency of your own trial
# ======================================================================================

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import warnings, itertools, time, tempfile, zipfile
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (14, 5)
np.random.seed(42); tf.keras.utils.set_random_seed(42)
OUT = tempfile.mkdtemp(prefix="traffic_outputs_")
START_TIME = time.time()
summary = []

def print(*args, **kwargs):
    message = " ".join(str(x) for x in args)
    if message.strip():
        st.write(message)

def display(obj):
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        st.dataframe(obj, use_container_width=True)
    else:
        st.write(obj)

def step(n, title, why):
    # Dashboard routing only: computations below remain the original notebook code.
    section_by_step = {
        1: "Overview", 2: "Overview", 3: "Overview", 4: "Overview",
        5: "Model comparison", 6: "ARIMA", 7: "Model comparison",
        8: "Model comparison", 9: "Future forecast",
        10: "Overview", 11: "Overview", 12: "Overview", 13: "Dataset",
    }
    if hasattr(st, "set_section"):
        st.set_section(section_by_step.get(n, "Overview"))
    st.divider()
    st.header(f"STEP {n}: {title}")
    st.caption(f"WHAT & WHY: {why}")

def note(txt):
    print(txt); summary.append(txt)

def show():
    fig = plt.gcf()
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

def metrics(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float); err = p - y
    ape = np.abs(err) / np.where(y == 0, np.nan, np.abs(y))
    return {"MAE": np.mean(np.abs(err)), "RMSE": np.sqrt(np.mean(err ** 2)),
            "MAPE (%)": np.nanmean(ape) * 100,
            "sMAPE (%)": np.mean(2 * np.abs(err) / (np.abs(y) + np.abs(p) + 1e-9)) * 100,
            "R2": r2_score(y, p), "Bias (+over / -under)": err.mean(),
            "Within +-10% (% of days)": np.mean(ape[np.isfinite(ape)] <= 0.10) * 100 if np.isfinite(ape).any() else np.nan}

# =====================================================================================
step(1, "DATA COLLECTION", "Upload the same real daily website-traffic CSV used by the original analysis. No synthetic data are generated.")
if TRAFFIC_UPLOAD is None:
    st.error("Upload a daily website traffic CSV in the sidebar, then click Run analysis.")
    st.stop()
DATA_DIR = tempfile.mkdtemp(prefix="traffic_data_")
path = os.path.join(DATA_DIR, TRAFFIC_UPLOAD.name)
with open(path, "wb") as f:
    f.write(TRAFFIC_UPLOAD.getvalue())
df = pd.read_csv(path)
if df.empty:
    raise ValueError("The uploaded traffic dataset is empty.")
DATA_SOURCE = f"Uploaded CSV: {TRAFFIC_UPLOAD.name}"
print(f"Loaded: {path} | shape = {df.shape}")
print("\\nFirst 5 rows of raw data:")
display(df.head())
print("Raw data types:")
print(df.dtypes.to_string())

# =====================================================================================
step(2, "DATA PREPROCESSING", "Clean column names, convert text numbers ('2,146' -> 2146), parse dates, aggregate "
     "duplicates, force a continuous daily index, fill gaps and cap extreme outliers.")
# =====================================================================================
df.columns = [str(c).strip().replace(".", "_").replace(" ", "_") for c in df.columns]

date_col = None
for name in ["date", "datetime", "timestamp", "time", "day"]:
    for c in df.columns:
        if c.lower() == name and pd.to_datetime(df[c], errors="coerce").notna().mean() > 0.9:
            date_col = c; break
    if date_col: break
assert date_col, "No date column found - check your dataset."
print("Date column detected  :", date_col)

num_cols = []
for c in df.columns:
    if c == date_col or "day" in c.lower() or c.lower() in ("row", "index", "id"):
        continue
    conv = pd.to_numeric(df[c].astype(str).str.replace(",", "").str.strip(), errors="coerce")
    if conv.notna().mean() > 0.9:
        df[c] = conv; num_cols.append(c)
df = df[[date_col] + num_cols].copy()
df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
df = df.dropna(subset=[date_col])

dups = int(df[date_col].duplicated().sum())
if dups:
    print(f"{dups} rows share a date -> summing them per date (e.g. multiple pages/sites).")
    df = df.groupby(date_col)[num_cols].sum()
else:
    df = df.set_index(date_col)
df = df.sort_index(); df.index.name = "Date"

median_gap = df.index.to_series().diff().median()
if pd.notna(median_gap) and median_gap < pd.Timedelta(days=1):
    print("Data is finer than daily -> resampling to DAILY totals.")
    df = df.resample("D").sum()

TARGET = TARGET_COL or ("Unique_Visits" if "Unique_Visits" in num_cols else num_cols[0])
print("Target column (what we forecast):", TARGET)

df = df.asfreq("D")
missing_before = int(df[TARGET].isna().sum())
if len(df) < HORIZON * N_FOLDS + max(2 * WINDOW, 120):
    raise ValueError("Insufficient daily observations for the configured backtest and LSTM window.")
observed_target = df[TARGET].notna().copy()
# Forward fill uses only past observations, not future test values.
df[num_cols] = df[num_cols].ffill()
if df[TARGET].isna().any():
    raise ValueError("Target contains leading missing values; clean the source before running.")
# Do not cap held-out actuals or estimate thresholds using test values.
cutoff = len(df) - HORIZON * N_FOLDS
train_target = df[TARGET].iloc[:cutoff]
q1, q3 = train_target.quantile([0.25, 0.75]); iqr = q3 - q1
lo_cap, hi_cap = q1 - 3 * iqr, q3 + 3 * iqr
n_capped = int(((train_target < lo_cap) | (train_target > hi_cap)).sum())
df.loc[train_target.index, TARGET] = train_target.clip(lo_cap, hi_cap)
series = df[TARGET].astype(float)
if not observed_target.iloc[cutoff:].all():
    raise ValueError("Held-out period has missing target observations; use a complete test period rather than evaluating imputed actuals.")

quality = pd.DataFrame({"Metric": ["Start date", "End date", "Total days", "Missing days filled",
                                   "Duplicate-date rows merged", "Outliers capped (3xIQR)", "Mean/day",
                                   "Std dev", "Min", "Max", "Skewness"],
                        "Value": [series.index.min().date(), series.index.max().date(), len(series), missing_before,
                                  dups, n_capped, round(series.mean(), 1), round(series.std(), 1),
                                  round(series.min(), 1), round(series.max(), 1), round(series.skew(), 2)]})
print("\nDATA QUALITY REPORT"); display(quality)
print("Outlier capping applies only to training observations; test actuals are not capped.")
quality.to_csv(f"{OUT}/01_data_quality_report.csv", index=False)
df.to_csv(f"{OUT}/02_cleaned_data.csv")
if len(series) < 3 * 365:
    print("WARNING: less than 3 years of data - yearly seasonality will be hard to learn.")

# =====================================================================================
step(3, "EXPLORATORY DATA ANALYSIS (EDA)", "Visualise trend, spread, weekly/monthly/yearly seasonality and "
     "autocorrelation to understand the patterns the models must learn.")
# =====================================================================================
eda = pd.DataFrame({"visits": series})
eda["dow"] = eda.index.day_name(); eda["month"] = eda.index.month; eda["year"] = eda.index.year
order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# --- Trend with moving averages
plt.plot(series, alpha=0.35, label="Daily visits")
plt.plot(series.rolling(7).mean(), label="7-day average")
plt.plot(series.rolling(30).mean(), label="30-day average", linewidth=2)
plt.plot(series.rolling(365).mean(), label="365-day average (long-term trend)", color="red", linewidth=2.5)
plt.title(f"Daily {TARGET} over time, with 7-day, 30-day and 365-day moving averages")
plt.ylabel("Visits per day"); plt.legend(); show()

# --- Distribution
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
sns.histplot(series, kde=True, ax=ax[0], color="steelblue"); ax[0].set_title("How daily visits are distributed (histogram)")
sns.boxplot(x=series, ax=ax[1], color="lightgreen"); ax[1].set_title("Spread and outliers of daily visits (box plot)")
show()

# --- Day / month / year
fig, ax = plt.subplots(1, 3, figsize=(19, 4.5))
sns.boxplot(data=eda, x="dow", y="visits", order=order, ax=ax[0]); ax[0].tick_params(axis="x", rotation=45)
sns.barplot(data=eda, x="month", y="visits", ax=ax[1], errorbar=None, color="orange")
sns.barplot(data=eda, x="year", y="visits", ax=ax[2], errorbar=None, color="teal")
ax[0].set_title("Visits by day of week"); ax[1].set_title("Average daily visits by month")
ax[2].set_title("Average daily visits by year"); show()

# --- Heatmaps
fig, ax = plt.subplots(1, 2, figsize=(19, 5))
sns.heatmap(eda.pivot_table(values="visits", index="dow", columns="month", aggfunc="mean").reindex(order),
            cmap="YlOrRd", annot=True, fmt=".0f", ax=ax[0]); ax[0].set_title("Average visits: weekday vs month (darker = busier)")
sns.heatmap(eda.pivot_table(values="visits", index="year", columns="month", aggfunc="mean"),
            cmap="viridis", annot=True, fmt=".0f", ax=ax[1]); ax[1].set_title("Average visits: year vs month")
show()

# --- Decomposition
dec7 = seasonal_decompose(series, model="additive", period=7)
dec7.plot(); plt.gcf().set_size_inches(14, 9)
plt.suptitle("Weekly decomposition: series split into Trend + Weekly pattern + Leftover noise", y=1.02); show()
if len(series) >= 736:
    dec365 = seasonal_decompose(series.rolling(7, center=True).mean().dropna(), model="additive", period=365)
    dec365.plot(); plt.gcf().set_size_inches(14, 9)
    plt.suptitle("Yearly decomposition (7-day smoothed): Trend + Yearly pattern + Leftover noise", y=1.02); show()
seas_strength = max(0, 1 - np.var(dec7.resid.dropna()) / np.var((dec7.resid + dec7.seasonal).dropna()))
note(f"Weekly seasonality strength = {seas_strength:.2f} (0 = none, 1 = very strong) -> "
     f"{'strong weekly pattern: SARIMA/LSTM should beat plain ARIMA' if seas_strength > 0.3 else 'weak weekly pattern'}.")
print("Interpretation: this is a hypothesis; held-out model results determine which model performs best.")

# --- ACF / PACF on raw data
print("\nHOW TO READ ACF / PACF: every bar = relationship between a day's visits and the visits k days earlier "
      "(k = 'lag' on the x-axis). Bars outside the blue band are statistically real (not chance).\n"
      "  ACF  = TOTAL relationship at lag k.   PACF = DIRECT relationship at lag k (effect of in-between days removed).\n"
      "  On RAW data, tall bars at lags 7, 14, 21 prove a WEEKLY cycle exists.")
print("Statistical clarification: significant spikes suggest a weekly cycle; they are not proof, and confidence bands are approximate.")
fig, ax = plt.subplots(1, 2, figsize=(16, 4))
plot_acf(series, lags=60, ax=ax[0]); plot_pacf(series, lags=60, ax=ax[1])
ax[0].set_title("ACF of ORIGINAL visits (spikes at 7, 14, 21 = weekly cycle)")
ax[1].set_title("PACF of ORIGINAL visits (direct link to past days)")
for a in ax: a.set_xlabel("Lag (days ago)")
show()

# --- Engagement
FT = next((c for c in df.columns if "first" in c.lower()), None)
RET = next((c for c in df.columns if "return" in c.lower()), None)
PL = next((c for c in df.columns if "page" in c.lower()), None)
if FT and RET:
    m = df[[FT, RET]].resample("MS").sum()
    m.plot.area(figsize=(14, 4), alpha=0.7, color=["#4c72b0", "#dd8452"])
    plt.title("Monthly new (first-time) vs returning visitors"); plt.ylabel("Visits per month"); show()
if PL and "Unique_Visits" in df.columns:
    (df[PL] / df["Unique_Visits"].replace(0, np.nan)).rolling(30).mean().plot(figsize=(14, 3.5), color="purple")
    plt.title("Pages per visit (30-day average) - how deeply visitors browse"); plt.ylabel("Pages per visit"); show()

# =====================================================================================
step(4, "STATIONARITY ANALYSIS",
     "ARIMA-type models need a STATIONARY series (constant average level, no trend). Two tests:\n"
     "  ADF  : p < 0.05 => stationary.     KPSS : p > 0.05 => stationary.\n"
     "If NOT stationary we 'difference' the data:\n"
     "  1st difference  = today - yesterday                      -> removes the TREND        (this is 'd')\n"
     f"  Seasonal difference = today - same weekday last week (lag {SEASON}) -> removes the WEEKLY CYCLE (this is 'D')")
# =====================================================================================
def stat_row(x, name):
    x = x.dropna()
    a = adfuller(x, autolag="AIC")
    k = kpss(x, regression="c", nlags="auto")
    return {"Series version": name, "ADF statistic": round(a[0], 3), "ADF p-value": round(a[1], 4),
            "ADF verdict": "stationary" if a[1] < 0.05 else "NON-stationary",
            "KPSS p-value": round(k[1], 4), "KPSS verdict": "stationary" if k[1] > 0.05 else "NON-stationary"}
stationarity_train = series.iloc[:cutoff]
print("Stationarity tests for model selection use the training period only.")
stat_tbl = pd.DataFrame([stat_row(stationarity_train, "Original series"),
                         stat_row(stationarity_train.diff(), "After 1st difference (trend removed)"),
                         stat_row(stationarity_train.diff(SEASON), f"After seasonal difference lag {SEASON} (weekly cycle removed)"),
                         stat_row(stationarity_train.diff().diff(SEASON), "After BOTH differences")])
display(stat_tbl); stat_tbl.to_csv(f"{OUT}/03_stationarity_tests.csv", index=False)
d = 0 if adfuller(stationarity_train, autolag="AIC")[1] < 0.05 else 1
note(f"Chosen differencing order d = {d} (ADF p-value of original = {stat_tbl.loc[0,'ADF p-value']}). "
     f"Seasonal differencing D=1 (lag {SEASON}) is used in SARIMA.")

fig, ax = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
series.plot(ax=ax[0], title="ORIGINAL daily visits (contains trend + weekly cycle)")
series.diff().plot(ax=ax[1], title="AFTER 1st difference = today minus yesterday (trend removed, daily changes only)", color="orange")
series.diff().diff(SEASON).plot(ax=ax[2], title="AFTER 1st + seasonal difference (trend AND weekly cycle removed - should look like flat noise around 0)", color="green")
show()

stat_series = stationarity_train.diff().diff(SEASON).dropna() if d else stationarity_train.diff(SEASON).dropna()
print("\nHOW ACF / PACF HELP CHOOSE THE MODEL ORDERS (plots below use the DIFFERENCED data):\n"
      "  PACF -> last significant spike at small lags (1,2,3) suggests p (AR);  at lags 7, 14 suggests P (seasonal AR).\n"
      "  ACF  -> last significant spike at small lags (1,2,3) suggests q (MA);  at lags 7, 14 suggests Q (seasonal MA).\n"
      "  Reading bars by eye is rough, so Step 6 tests many combinations automatically (grid search).")
print("Interpretation: ADF rejects a unit root at p < 0.05; KPSS p > 0.05 fails to reject stationarity. These tests do not prove stationarity.")
fig, ax = plt.subplots(1, 2, figsize=(16, 4))
plot_acf(stat_series, lags=40, ax=ax[0]); plot_pacf(stat_series, lags=40, ax=ax[1])
ax[0].set_title("ACF of DIFFERENCED visits -> helps choose q (MA) and Q (seasonal MA)")
ax[1].set_title("PACF of DIFFERENCED visits -> helps choose p (AR) and P (seasonal AR)")
for a in ax: a.set_xlabel("Lag (days ago)")
show()

# =====================================================================================
step(5, "TRAIN / TEST DESIGN (WALK-FORWARD BACKTESTING)", f"Instead of one small test, the last {HORIZON*N_FOLDS} days "
     f"are split into {N_FOLDS} folds of {HORIZON} days. Each fold forecasts {HORIZON} days ahead using only the past, "
     "then the window moves forward. This mimics real-life use and gives a far more reliable accuracy estimate.")
# =====================================================================================
TEST_DAYS = HORIZON * N_FOLDS
test_start = len(series) - TEST_DAYS
train_full, test = series.iloc[:test_start], series.iloc[test_start:]
print(f"Training period : {train_full.index[0].date()} -> {train_full.index[-1].date()}  ({len(train_full)} days)")
print(f"Test period     : {test.index[0].date()} -> {test.index[-1].date()}  ({len(test)} days, {N_FOLDS} folds)")
MODELS = ["Naive", "ARIMA", "SARIMA", "LSTM", "Ensemble"]
MODEL_DESC = {"Naive": "Baseline: repeats the last week's pattern. Any real model must beat this.",
              "ARIMA": "Non-seasonal AutoRegressive Integrated Moving Average.",
              "SARIMA": "ARIMA + weekly seasonal terms (m=7).",
              "LSTM": f"Deep learning, {N_SEEDS}-seed average, uses {WINDOW}-day window + calendar features.",
              "Ensemble": "Average of SARIMA and LSTM forecasts."}

# =====================================================================================
step(6, "MODEL TUNING & TRAINING",
     "GRID SEARCH = try every combination of settings and keep the best one. Column meanings in the tables below:\n"
     "  p = AR order        : how many past DAYS' values the model looks at (guided by PACF)\n"
     "  d = differencing    : how many times the trend is removed (from the stationarity test)\n"
     "  q = MA order        : how many past forecast ERRORS the model uses (guided by ACF)\n"
     "  P, D, Q             : same as p, d, q but at the WEEKLY (seasonal) level (guided by lags 7, 14 on ACF/PACF)\n"
     "  m = season length   : 7 days\n"
     "  AIC / BIC           : fit score that penalises complexity (BIC penalises more). LOWER IS BETTER.\n"
     "  The row with the LOWEST AIC becomes the model that is used.")
# =====================================================================================
tune = train_full.iloc[-730:]
st.set_section("ARIMA") if hasattr(st, "set_section") else None
st.subheader("ARIMA — non-seasonal model")
print("6a. ARIMA grid search: p = 0..3 and q = 0..3 -> 16 models tested ...")
rows = []
for p, q in itertools.product(range(4), range(4)):
    try:
        r = ARIMA(tune, order=(p, d, q)).fit()
        rows.append({"p (AR order)": p, "d (differencing)": d, "q (MA order)": q, "AIC": r.aic, "BIC": r.bic})
    except Exception: pass
arima_grid = pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)
best_arima = (int(arima_grid.iloc[0, 0]), int(arima_grid.iloc[0, 1]), int(arima_grid.iloc[0, 2]))
print("Top 5 ARIMA candidates (lowest AIC first):"); display(arima_grid.head(5).round(2))
print("Best ARIMA (p,d,q):", best_arima)

st.set_section("SARIMA") if hasattr(st, "set_section") else None
st.subheader("SARIMA — weekly seasonal model")
print("\n6b. SARIMA grid search: p,q = 0..2 (9 combos) x 3 seasonal (P,Q) options -> 27 models - takes a few minutes ...")
rows = []
for p, q, (P, Q) in itertools.product(range(3), range(3), [(0, 1), (1, 1), (1, 0)]):
    try:
        r = SARIMAX(tune, order=(p, d, q), seasonal_order=(P, 1, Q, SEASON), enforce_stationarity=False,
                    enforce_invertibility=False).fit(disp=False, maxiter=100)
        rows.append({"p (AR)": p, "d (differencing)": d, "q (MA)": q, "P (seasonal AR)": P,
                     "D (seasonal diff)": 1, "Q (seasonal MA)": Q, "m (season length)": SEASON, "AIC": r.aic})
    except Exception: pass
sarima_grid = pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)
b = sarima_grid.iloc[0]
best_sarima = ((int(b["p (AR)"]), d, int(b["q (MA)"])), (int(b["P (seasonal AR)"]), 1, int(b["Q (seasonal MA)"]), SEASON))
print("Top 5 SARIMA candidates (lowest AIC first):"); display(sarima_grid.head(5).round(2))
print("Best SARIMA (p,d,q)(P,D,Q,m):", best_sarima)
arima_grid.to_csv(f"{OUT}/04_arima_grid_search.csv", index=False)
sarima_grid.to_csv(f"{OUT}/05_sarima_grid_search.csv", index=False)

print("\n6c. Fitting ARIMA & SARIMA on the full training period ...")
arima_bt = ARIMA(train_full, order=best_arima).fit()
sarima_bt = SARIMAX(train_full, order=best_sarima[0], seasonal_order=best_sarima[1],
                    enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=200)

st.set_section("LSTM") if hasattr(st, "set_section") else None
st.subheader("LSTM — deep-learning model")
print("\n6d. Training LSTM (calendar features + multi-seed) ...")
def cal_feats(idx):
    dow, doy = idx.dayofweek.values, idx.dayofyear.values
    return np.column_stack([np.sin(2*np.pi*dow/7), np.cos(2*np.pi*dow/7),
                            np.sin(2*np.pi*doy/365.25), np.cos(2*np.pi*doy/365.25)])
def make_matrix(values, idx, scaler):
    return np.column_stack([scaler.transform(np.asarray(values).reshape(-1, 1)).ravel(), cal_feats(idx)])
def make_seqs(M, window):
    X = np.array([M[i - window:i] for i in range(window, len(M))]); y = M[window:, 0]
    return X, y
def build_lstm(window, nfeat):
    m = Sequential([Input(shape=(window, nfeat)), LSTM(64, return_sequences=True), Dropout(0.2),
                    LSTM(32), Dropout(0.2), Dense(16, activation="relu"), Dense(1)])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse"); return m
def train_lstms(M, tag):
    X, y = make_seqs(M, WINDOW); models, hists = [], []
    for s in range(N_SEEDS):
        tf.keras.utils.set_random_seed(100 + s)
        m = build_lstm(WINDOW, M.shape[1])
        h = m.fit(X, y, epochs=EPOCHS, batch_size=32, validation_split=0.1, verbose=0, shuffle=True,
                  callbacks=[EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
                             ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5)])
        print(f"   [{tag}] seed {s+1}/{N_SEEDS}: stopped after {len(h.history['loss'])} epochs | "
              f"best val_loss = {min(h.history['val_loss']):.5f}")
        models.append(m); hists.append(h.history)
    return models, hists
def lstm_forecast(models, M_hist, future_idx):
    cf = cal_feats(future_idx); buf = M_hist[-WINDOW:].copy(); out = []
    for t in range(len(future_idx)):
        x = buf[None, :, :]
        p = float(np.mean([mm(x, training=False).numpy()[0, 0] for mm in models]))
        out.append(p); buf = np.vstack([buf[1:], np.r_[p, cf[t]]])
    return np.array(out)

sc_bt = MinMaxScaler().fit(train_full.values.reshape(-1, 1))
M_all = make_matrix(series.values, series.index, sc_bt)
lstm_bt, lstm_hist = train_lstms(M_all[:test_start], "backtest")
for i, h in enumerate(lstm_hist):
    plt.plot(h["loss"], color="tab:blue", alpha=0.6, label="Training error" if i == 0 else None)
    plt.plot(h["val_loss"], color="tab:red", alpha=0.6, label="Validation error" if i == 0 else None)
plt.yscale("log"); plt.title("LSTM learning curves, all seeds (validation error should flatten, not rise)")
plt.xlabel("Epoch"); plt.ylabel("Loss (log scale)"); plt.legend(); show()

# =====================================================================================
step(7, "WALK-FORWARD BACKTEST", f"Each of the {N_FOLDS} folds: use only data before the fold, forecast the next "
     f"{HORIZON} days with every model, compare with what really happened.")
# =====================================================================================
recs = []
for k in range(N_FOLDS):
    s = test_start + k * HORIZON
    hist, tgt = series.iloc[:s], series.iloc[s:s + HORIZON]
    p_naive = np.tile(hist.values[-SEASON:], HORIZON // SEASON + 1)[:HORIZON]
    p_arima = arima_bt.apply(hist, refit=False).forecast(HORIZON).values
    p_sarima = sarima_bt.apply(hist, refit=False).forecast(HORIZON).values
    p_lstm = sc_bt.inverse_transform(lstm_forecast(lstm_bt, M_all[:s], tgt.index).reshape(-1, 1)).ravel()
    p_ens = (p_sarima + p_lstm) / 2
    for i in range(HORIZON):
        recs.append({"Date": tgt.index[i], "Fold": k + 1, "Horizon_Day": i + 1, "Actual": tgt.values[i],
                     "Naive": p_naive[i], "ARIMA": p_arima[i], "SARIMA": p_sarima[i], "LSTM": p_lstm[i],
                     "Ensemble": p_ens[i]})
    print(f"Fold {k+1:>2}/{N_FOLDS} {tgt.index[0].date()} -> {tgt.index[-1].date()} | MAPE%: " +
          " | ".join(f"{m} {metrics(tgt.values, v)['MAPE (%)']:.1f}" for m, v in
                     zip(MODELS, [p_naive, p_arima, p_sarima, p_lstm, p_ens])))
bt = pd.DataFrame(recs)
for m in MODELS:
    bt[f"Error_{m}"] = bt[m] - bt["Actual"]
    bt[f"APE%_{m}"] = np.abs(bt[m] - bt["Actual"]) / bt["Actual"].abs().replace(0, np.nan) * 100
bt["Day_Name"] = bt["Date"].dt.day_name()
bt.round(2).to_csv(f"{OUT}/06_backtest_predictions_detailed.csv", index=False)

# =====================================================================================
step(8, "MODEL EVALUATION", "MAE = avg error in visitors; RMSE = like MAE but punishes big misses; MAPE = avg % error; "
     "sMAPE = symmetric %; R2 = share of variation explained; Bias = systematic over/under-forecasting.")
# =====================================================================================
res = pd.DataFrame({m: metrics(bt["Actual"], bt[m]) for m in MODELS}).T
res["Rank (by RMSE)"] = res["RMSE"].rank(method="min").astype(int)
res["RMSE improvement vs Naive (%)"] = (1 - res["RMSE"] / res.loc["Naive", "RMSE"]) * 100
res["Description"] = pd.Series(MODEL_DESC)
res = res.sort_values("Rank (by RMSE)")
print(f"OVERALL RESULTS on {len(bt)} test days (lower error = better):"); display(res.drop(columns="Description").round(2))
res.round(3).to_csv(f"{OUT}/07_model_comparison.csv")

cands = ["ARIMA", "SARIMA", "LSTM", "Ensemble"]
best = res.loc[cands, "RMSE"].idxmin()
note(f"BEST MODEL (lowest RMSE among ARIMA/SARIMA/LSTM/Ensemble): {best} | "
     f"MAPE {res.loc[best,'MAPE (%)']:.2f}% | MAE {res.loc[best,'MAE']:.0f} visitors/day | "
     f"R2 {res.loc[best,'R2']:.3f} | RMSE improvement vs naive baseline: {res.loc[best,'RMSE improvement vs Naive (%)']:.1f}%.")

fold_rows = []
for k, g in bt.groupby("Fold"):
    for m in MODELS:
        fold_rows.append({"Fold": k, "Start": g.Date.min().date(), "End": g.Date.max().date(), "Model": m,
                          **{kk: v for kk, v in metrics(g["Actual"], g[m]).items() if kk in ["MAE", "RMSE", "MAPE (%)"]}})
fold_df = pd.DataFrame(fold_rows); fold_df.round(2).to_csv(f"{OUT}/08_metrics_per_fold.csv", index=False)
fold_pivot = fold_df.pivot(index="Fold", columns="Model", values="MAPE (%)")[MODELS]
print("\nMAPE (%) per fold (stability check - consistent values = reliable model):")
display(fold_pivot.round(2))

hor_df = bt.groupby("Horizon_Day")[[f"APE%_{m}" for m in MODELS]].mean()
hor_df.columns = MODELS; hor_df.round(2).to_csv(f"{OUT}/09_error_by_forecast_horizon.csv")
dow_err = bt.groupby("Day_Name")[[f"APE%_{m}" for m in MODELS]].mean().reindex(order)
dow_err.columns = MODELS; dow_err.round(2).to_csv(f"{OUT}/10_error_by_weekday.csv")
print("\nAverage % error by weekday:"); display(dow_err.round(2))

# ---- Evaluation visuals ----
colors = {"Naive": "gray", "ARIMA": "tab:blue", "SARIMA": "tab:green", "LSTM": "tab:red", "Ensemble": "tab:purple"}
fig, axes = plt.subplots(len(MODELS), 1, figsize=(16, 3.2 * len(MODELS)), sharex=True)
for ax, m in zip(axes, MODELS):
    ax.plot(bt["Date"], bt["Actual"], color="black", lw=1.5, label="Actual visits")
    ax.plot(bt["Date"], bt[m], color=colors[m], lw=1.2, label=f"{m} prediction")
    for k in range(1, N_FOLDS): ax.axvline(bt["Date"].iloc[k * HORIZON], color="lightgray", ls=":")
    ax.set_title(f"{m}: actual vs predicted over the test period | MAPE {res.loc[m,'MAPE (%)']:.1f}% | RMSE {res.loc[m,'RMSE']:.0f}")
    ax.legend(loc="upper left")
show()

zoom = bt[bt["Fold"] == N_FOLDS]
plt.plot(zoom["Date"], zoom["Actual"], "k-o", lw=2, label="Actual visits")
for m in MODELS[1:]: plt.plot(zoom["Date"], zoom[m], "--", color=colors[m], label=m)
plt.title("Zoom on the last backtest fold (30 days): actual vs each model"); plt.ylabel("Visits")
plt.legend(); plt.xticks(rotation=30); show()

fig, ax = plt.subplots(1, 4, figsize=(20, 4.5))
for a, m in zip(ax, MODELS[1:]):
    a.scatter(bt["Actual"], bt[m], s=8, alpha=0.5, color=colors[m])
    lim = [bt["Actual"].min(), bt["Actual"].max()]; a.plot(lim, lim, "k--")
    a.set_title(f"{m}: predicted vs actual (dashed = perfect)")
    a.set_xlabel("Actual visits"); a.set_ylabel("Predicted visits")
show()

fig, ax = plt.subplots(1, 3, figsize=(19, 4.5))
res.loc[MODELS, ["MAE", "RMSE"]].plot.bar(ax=ax[0], rot=0); ax[0].set_title("Error in visitors per day (lower = better)")
res.loc[MODELS, ["MAPE (%)", "sMAPE (%)"]].plot.bar(ax=ax[1], rot=0, color=["#55a868", "#c44e52"]); ax[1].set_title("Error in % (lower = better)")
res.loc[MODELS, "R2"].plot.bar(ax=ax[2], rot=0, color="teal"); ax[2].set_title("R2 score (higher = better)")
show()

fig, ax = plt.subplots(1, 2, figsize=(18, 5))
sns.heatmap(fold_pivot, annot=True, fmt=".1f", cmap="RdYlGn_r", ax=ax[0]); ax[0].set_title("MAPE % per backtest fold (green = good)")
for m in MODELS: ax[1].plot(hor_df.index, hor_df[m], label=m, color=colors[m])
ax[1].set_title("Error grows the further ahead we forecast"); ax[1].set_xlabel("Days ahead"); ax[1].set_ylabel("MAPE (%)"); ax[1].legend()
show()

resid = bt[f"Error_{best}"]
fig, ax = plt.subplots(2, 2, figsize=(16, 8))
ax[0, 0].plot(bt["Date"], resid, lw=0.8); ax[0, 0].axhline(0, color="red"); ax[0, 0].set_title(f"{best}: prediction errors over time")
sns.histplot(resid, kde=True, ax=ax[0, 1]); ax[0, 1].set_title("Error distribution (should be centred on 0)")
stats.probplot(resid, plot=ax[1, 0]); ax[1, 0].set_title("Q-Q plot (straight line = normally distributed errors)")
plot_acf(resid, lags=30, ax=ax[1, 1]); ax[1, 1].set_title("Error ACF (no spikes = no pattern left unexplained)")
show()

# Additional model comparison visuals
fig, ax = plt.subplots(figsize=(12, 5))
sns.heatmap(dow_err, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax)
ax.set_title("Mean absolute percentage error by weekday and model")
ax.set_xlabel("Forecasting model"); ax.set_ylabel("Weekday")
show()

fig, ax = plt.subplots(1, 2, figsize=(15, 5))
error_data = bt[[f"Error_{m}" for m in MODELS]].copy()
error_data.columns = MODELS
sns.boxplot(data=error_data, ax=ax[0]); ax[0].axhline(0, color="black", ls="--")
ax[0].set_title("Signed forecast error distribution by model"); ax[0].set_ylabel("Predicted minus actual visits")
res.loc[MODELS, "RMSE improvement vs Naive (%)"].plot.bar(ax=ax[1], rot=0, color=[colors[m] for m in MODELS])
ax[1].axhline(0, color="black", ls="--"); ax[1].set_title("RMSE improvement relative to seasonal naive")
ax[1].set_ylabel("Improvement (%)")
show()

fig, ax = plt.subplots(figsize=(14, 5))
for m in MODELS:
    ax.plot(bt["Date"], bt[f"Error_{m}"].abs().rolling(30).mean(), label=m, color=colors[m])
ax.set_title("Rolling mean absolute error over the backtest"); ax.set_ylabel("Mean absolute error (visits)")
ax.legend(); show()

# =====================================================================================
step(9, "FUTURE TRAFFIC PREDICTION", f"Refit every model on ALL data, forecast the next {FUTURE_DAYS} days. "
     "Uncertainty range = 5th-95th percentile of the best model's backtest errors (a 90% interval).")
# =====================================================================================
future_idx = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=FUTURE_DAYS, freq="D")
f_arima = ARIMA(series, order=best_arima).fit().forecast(FUTURE_DAYS).values
sar_final = SARIMAX(series, order=best_sarima[0], seasonal_order=best_sarima[1], enforce_stationarity=False,
                    enforce_invertibility=False).fit(disp=False, maxiter=200)
sar_fc = sar_final.get_forecast(FUTURE_DAYS); f_sarima = sar_fc.predicted_mean.values
sar_ci = sar_fc.conf_int(alpha=0.05).values
sc_f = MinMaxScaler().fit(series.values.reshape(-1, 1))
M_f = make_matrix(series.values, series.index, sc_f)
lstm_f, _ = train_lstms(M_f, "final")
f_lstm = sc_f.inverse_transform(lstm_forecast(lstm_f, M_f, future_idx).reshape(-1, 1)).ravel()
f_ens = (f_sarima + f_lstm) / 2

fc = pd.DataFrame({"Date": future_idx, "Forecast_ARIMA": f_arima, "Forecast_SARIMA": f_sarima,
                   "Forecast_LSTM": f_lstm, "Forecast_Ensemble": f_ens}).set_index("Date").clip(lower=0)
fc["Best_Model"] = best
fc["Predicted_Visits"] = fc[f"Forecast_{best}"]
elo, ehi = np.quantile(bt["Actual"] - bt[best], [0.05, 0.95])
fc["Lower_90"] = (fc["Predicted_Visits"] + elo).clip(lower=0); fc["Upper_90"] = (fc["Predicted_Visits"] + ehi).clip(lower=0)
fc["SARIMA_Lower_95"] = np.clip(sar_ci[:, 0], 0, None); fc["SARIMA_Upper_95"] = np.clip(sar_ci[:, 1], 0, None)

last365 = series.iloc[-365:]; q25, q75 = last365.quantile([0.25, 0.75])
wd_norm = last365.groupby(last365.index.dayofweek).mean()
fc["Day_Name"] = fc.index.day_name(); fc["ISO_Week"] = fc.index.isocalendar().week.values
fc["Month"] = fc.index.month; fc["Is_Weekend"] = fc.index.dayofweek >= 5
fc["Traffic_Level"] = np.select([fc["Predicted_Visits"] >= q75, fc["Predicted_Visits"] <= q25], ["High", "Low"], "Normal")
fc["Vs_Same_Weekday_Avg_Pct"] = (fc["Predicted_Visits"] / fc.index.dayofweek.map(wd_norm).values - 1) * 100
act = {"High": "Consider launches and featured products; prepare servers and support",
       "Low": "Candidate period for testing discounts, email or push campaigns",
       "Normal": "Business as usual; A/B test pages and checkout"}
fc["Recommended_Action"] = fc["Traffic_Level"].map(act)
fc = fc[["Day_Name", "ISO_Week", "Month", "Is_Weekend", "Forecast_ARIMA", "Forecast_SARIMA", "Forecast_LSTM",
         "Forecast_Ensemble", "Best_Model", "Predicted_Visits", "Lower_90", "Upper_90", "SARIMA_Lower_95",
         "SARIMA_Upper_95", "Traffic_Level", "Vs_Same_Weekday_Avg_Pct", "Recommended_Action"]]
fc.round(2).to_csv(f"{OUT}/11_future_forecast_detailed.csv")

print(f"FORECAST for next {FUTURE_DAYS} days (first 14 shown):")
display(fc[["Day_Name", "Predicted_Visits", "Lower_90", "Upper_90", "Traffic_Level", "Recommended_Action"]].head(14).round(0))

plt.plot(series.iloc[-120:], color="steelblue", label="Historical (last 120 days)")
plt.plot(fc["Predicted_Visits"], color="red", lw=2, label=f"Forecast ({best})")
plt.fill_between(fc.index, fc["Lower_90"].to_numpy(dtype=float), fc["Upper_90"].to_numpy(dtype=float), color="red", alpha=0.18, label="approximate 90% empirical range")
plt.title(f"Website traffic forecast for the next {FUTURE_DAYS} days (best model: {best})")
plt.ylabel("Visits per day"); plt.legend(); show()

for c in ["Forecast_ARIMA", "Forecast_SARIMA", "Forecast_LSTM", "Forecast_Ensemble"]:
    plt.plot(fc[c], label=c.replace("Forecast_", ""))
plt.title("Future forecast from every model (closer agreement = more confidence)")
plt.ylabel("Visits per day"); plt.legend(); show()

wk = fc.groupby("ISO_Week")["Predicted_Visits"].sum()
wk.plot.bar(color="slateblue", figsize=(12, 4)); plt.title("Predicted total visits per ISO week (forecast period)")
plt.xlabel("ISO week number"); plt.ylabel("Total visits"); show()

# =====================================================================================
step(10, "BUSINESS INSIGHT GENERATION", "Convert patterns and forecasts into decisions: when to advertise, "
      "when to discount, which visitors to target.")
# =====================================================================================
overall = series.mean()
wd = eda.groupby("dow")["visits"].agg(["mean", "median", "std", "min", "max"]).reindex(order)
wd["Index (100=avg)"] = wd["mean"] / overall * 100
wd["Share of weekly traffic (%)"] = wd["mean"] / wd["mean"].sum() * 100
wd["Level"] = np.where(wd["Index (100=avg)"] >= 105, "High", np.where(wd["Index (100=avg)"] <= 95, "Low", "Normal"))
mo = eda.groupby("month")["visits"].agg(["mean", "median", "std"])
mo["Index (100=avg)"] = mo["mean"] / overall * 100
mo["Level"] = np.where(mo["Index (100=avg)"] >= 105, "High", np.where(mo["Index (100=avg)"] <= 95, "Low", "Normal"))
print("WEEKDAY PATTERN:"); display(wd.round(1)); print("MONTHLY PATTERN:"); display(mo.round(1))
wd.round(2).to_csv(f"{OUT}/12_insights_weekday.csv"); mo.round(2).to_csv(f"{OUT}/13_insights_monthly.csv")

wkend = eda[eda.dow.isin(["Saturday", "Sunday"])]["visits"].mean(); wkday = eda[~eda.dow.isin(["Saturday", "Sunday"])]["visits"].mean()
note(f"\n1) Busiest weekday: {wd['mean'].idxmax()} ({wd['mean'].max():.0f}/day). Quietest: {wd['mean'].idxmin()} ({wd['mean'].min():.0f}/day).")
note(f"2) Busiest month: {mo['mean'].idxmax()} ({mo['mean'].max():.0f}/day). Quietest month: {mo['mean'].idxmin()} ({mo['mean'].min():.0f}/day).")
note(f"3) Weekday avg {wkday:.0f} vs weekend avg {wkend:.0f} ({(wkend/wkday-1)*100:+.1f}% on weekends).")

yearly = eda.groupby("year")["visits"].agg(["mean", "count"]); yearly["YoY growth (%)"] = yearly["mean"].pct_change() * 100
print("\nYEAR-OVER-YEAR (years with few days are partial):"); display(yearly.round(1))
yearly.round(2).to_csv(f"{OUT}/14_insights_yearly.csv")
l90, p90 = series.iloc[-90:].mean(), series.iloc[-180:-90].mean()
note(f"4) Recent momentum: last 90 days avg {l90:.0f} vs previous 90 days {p90:.0f} ({(l90/p90-1)*100:+.1f}%).")

if FT and RET:
    eng = df.groupby(df.index.day_name())[[FT, RET] + ([PL] if PL else [])].mean().reindex(order)
    eng["Returning share (%)"] = eng[RET] / (eng[FT] + eng[RET]) * 100
    if PL: eng["Pages per visit"] = eng[PL] / df[TARGET].groupby(df.index.day_name()).mean().reindex(order)
    print("\nENGAGEMENT BY WEEKDAY:"); display(eng.round(2)); eng.round(2).to_csv(f"{OUT}/15_insights_engagement_weekday.csv")
    note(f"5) Best day to ACQUIRE new customers: {eng[FT].idxmax()}. Best day to ENGAGE returning customers: {eng[RET].idxmax()}. "
         f"Overall returning share: {df[RET].sum()/(df[FT].sum()+df[RET].sum())*100:.1f}%.")

nxt30 = fc["Predicted_Visits"].iloc[:30].sum(); prv30 = series.iloc[-30:].sum()
note(f"6) Forecast: next 30 days ~{nxt30:,.0f} visits vs last 30 days {prv30:,.0f} ({(nxt30/prv30-1)*100:+.1f}%).")
peaks, lows = fc["Predicted_Visits"].nlargest(5).sort_index(), fc["Predicted_Visits"].nsmallest(5).sort_index()
note("7) Predicted PEAK days (ads / launches): " + "; ".join(f"{i.date()} {i.day_name()[:3]} ({v:,.0f})" for i, v in peaks.items()))
note("8) Predicted LOW days (promotions / campaigns): " + "; ".join(f"{i.date()} {i.day_name()[:3]} ({v:,.0f})" for i, v in lows.items()))
lvl = fc["Traffic_Level"].value_counts()
note(f"9) Of the next {FUTURE_DAYS} days: " + ", ".join(f"{k} = {v} days" for k, v in lvl.items()) + ".")
note("10) No sales or revenue forecast is generated for the traffic website: its dataset does not contain transaction outcomes. Real campaign outcomes are analysed separately below.")
note("\nRECOMMENDATIONS:\n"
     " - Consider testing ads, launches and featured products on High-traffic days/weeks.\n"
     " - Test discounts, flash sales and email/push campaigns on Low-traffic days against a control group.\n"
     " - Run SEO/content and re-engagement campaigns in the quietest months.\n"
     " - Target new-visitor acquisition on the best acquisition day and loyalty offers on returning-visitor days.\n"
     " - Scale servers and customer support ahead of predicted peaks; schedule maintenance on predicted low days.")

# Business planning visuals
fig, ax = plt.subplots(figsize=(15, 5))
level_colors = {"High": "seagreen", "Normal": "steelblue", "Low": "indianred"}
ax.bar(fc.index, fc["Predicted_Visits"], color=fc["Traffic_Level"].map(level_colors))
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, label=k) for k, c in level_colors.items()])
ax.set_title("Daily traffic forecast by expected traffic level"); ax.set_ylabel("Predicted visits")
show()

fig, ax = plt.subplots(figsize=(15, 5))
ax.plot(fc.index, fc["Vs_Same_Weekday_Avg_Pct"], label="Forecast versus historical weekday average")
ax.axhline(0, color="gray", ls="--", label="Historical weekday average")
ax.set_title("Forecast traffic relative to observed historical weekday averages")
ax.set_ylabel("Difference (%)"); ax.legend(); show()

# =====================================================================================
step(11, "VISUALIZATION DASHBOARD", "One-page summary of forecasts, patterns, model accuracy and recommendations.")
# =====================================================================================
fig, ax = plt.subplots(3, 2, figsize=(19, 15))
ax[0, 0].plot(series.iloc[-150:], label="Historical"); ax[0, 0].plot(fc["Predicted_Visits"], color="red", label="Forecast")
ax[0, 0].fill_between(fc.index, fc["Lower_90"].to_numpy(dtype=float), fc["Upper_90"].to_numpy(dtype=float), color="red", alpha=0.15); ax[0, 0].set_title("Traffic forecast with 90% interval"); ax[0, 0].legend()
wd["mean"].plot.bar(ax=ax[0, 1], color="teal", rot=45); ax[0, 1].axhline(overall, color="red", ls="--"); ax[0, 1].set_title("Average visits by weekday (red = overall average)")
mo["mean"].plot.bar(ax=ax[1, 0], color="orange", rot=0); ax[1, 0].axhline(overall, color="red", ls="--"); ax[1, 0].set_title("Average visits by month")
res.loc[MODELS, "RMSE"].plot.bar(ax=ax[1, 1], color=[colors[m] for m in MODELS], rot=0); ax[1, 1].set_title("Model RMSE (lower = better)")
res.loc[MODELS, "MAPE (%)"].plot.bar(ax=ax[2, 0], color=[colors[m] for m in MODELS], rot=0); ax[2, 0].set_title("Model MAPE % (lower = better)")
lvl.reindex(["High", "Normal", "Low"]).fillna(0).plot.bar(ax=ax[2, 1], color=["green", "gray", "red"], rot=0)
ax[2, 1].set_title(f"Forecast days by traffic level (next {FUTURE_DAYS} days)")
plt.suptitle("Website Traffic Dashboard", fontsize=20, y=1.0); show()

# =====================================================================================
step(12, "REAL BUSINESS IMPACT VALIDATION", "Use measured outcomes from a separate randomized email experiment, "
     "and optionally a same-website randomized trial of the forecast-guided policy. Do not join unrelated datasets.")
# =====================================================================================
import io, hashlib
import requests
from statsmodels.stats.multitest import multipletests

HILLSTROM_REFERENCE = "https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html"
HILLSTROM_RELEASE = "https://github.com/maks-sh/scikit-uplift-data/releases/download/hillstrom-v1/hillstorm_no_indices.csv.gz"
HILLSTROM_MD5 = "a68a81291f53a14f4e29002629803ba3"
HILLSTROM_ORIGINAL = "https://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"


def validate_experiment(raw, arms, group_col):
    """One row per independently randomized customer; no missing outcome imputation."""
    raw = raw.copy()
    raw.columns = raw.columns.astype(str).str.strip().str.lower()
    required = [group_col, "visit", "conversion", "spend"]
    if not set(required).issubset(raw.columns):
        raise ValueError(f"Required columns: {required}")
    if raw[required].isna().any().any():
        raise ValueError("Missing assignments or outcomes; investigate before estimating effects.")
    raw[group_col] = raw[group_col].astype(str).str.strip()
    if set(raw[group_col].unique()) != set(arms):
        raise ValueError(f"Expected exactly these assignment groups: {arms}")
    for col in ["visit", "conversion", "spend"]:
        raw[col] = pd.to_numeric(raw[col], errors="raise")
        if not np.isfinite(raw[col]).all():
            raise ValueError(f"Non-finite values in {col}")
    for col in ["visit", "conversion"]:
        if not raw[col].isin([0, 1]).all():
            raise ValueError(f"{col} must be a binary 0/1 outcome.")
    if (raw["spend"] < 0).any():
        raise ValueError("spend must be nonnegative gross customer spending.")
    if raw.groupby(group_col).size().min() < 2:
        raise ValueError("Every assignment arm needs at least two customers.")
    return raw


def load_hillstrom():
    arms = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]
    def check(raw):
        raw = validate_experiment(raw, arms, "segment")
        if len(raw) != 64000:
            raise ValueError(f"Expected 64,000 Hillstrom records; received {len(raw)}.")
        return raw
    if HILLSTROM_CSV_PATH:
        return check(pd.read_csv(HILLSTROM_CSV_PATH)), "Local Hillstrom CSV (user supplied)"
    failures = []
    for url, compressed in [(HILLSTROM_RELEASE, True), (HILLSTROM_ORIGINAL, False)]:
        try:
            response = requests.get(url, timeout=(15, 60))
            response.raise_for_status()
            payload = response.content
            if compressed and hashlib.md5(payload).hexdigest() != HILLSTROM_MD5:
                raise ValueError("Published dataset checksum does not match.")
            return check(pd.read_csv(io.BytesIO(payload), compression="gzip" if compressed else None)), url
        except Exception as exc:
            failures.append(f"{url}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Real campaign download failed. Set HILLSTROM_CSV_PATH to an authentic local CSV. " + " | ".join(failures))


def experiment_results(data, group_col, arms, currency):
    """Intention-to-treat effects: all assigned customers, including non-visitors and non-buyers."""
    group = data.groupby(group_col, sort=False)
    kpi = group.agg(Customers=("visit", "size"), Visitors=("visit", "sum"),
                    Purchasers=("conversion", "sum"), Total_Revenue=("spend", "sum")).reindex(arms)
    kpi["Visit_Rate_Pct"] = 100 * kpi.Visitors / kpi.Customers
    kpi["Conversion_Rate_Pct"] = 100 * kpi.Purchasers / kpi.Customers
    kpi["Revenue_Per_Assigned_Customer"] = kpi.Total_Revenue / kpi.Customers
    kpi["Revenue_Per_Purchaser"] = kpi.Total_Revenue / kpi.Purchasers.replace(0, np.nan)
    # Each record is a customer, not an order; spending per purchaser is not AOV.
    visiting_buyers = data.loc[(data.visit == 1) & (data.conversion == 1)].groupby(group_col).size().reindex(arms, fill_value=0)
    kpi["Purchasing_Visitors"] = visiting_buyers
    kpi["Purchase_Rate_Among_Visitors_Pct"] = 100 * visiting_buyers / kpi.Visitors.replace(0, np.nan)
    kpi["Currency"] = currency
    kpi.index.name = "Assigned_Group"
    # Difference in means and Welch 95% CI (large-sample approximation for binary and spend outcomes).
    # Holm adjustment across all campaign/outcome comparisons controls familywise testing error.
    rows = []
    for arm in arms[1:]:
        for outcome, name, scale, unit in [("visit", "Visit rate", 100, "percentage points"),
                                           ("conversion", "Purchase conversion", 100, "percentage points"),
                                           ("spend", "Revenue per assigned customer", 1, currency)]:
            a = data.loc[data[group_col] == arm, outcome].to_numpy(float)
            b = data.loc[data[group_col] == arms[0], outcome].to_numpy(float)
            delta = a.mean() - b.mean()
            va, vb = a.var(ddof=1)/len(a), b.var(ddof=1)/len(b)
            se = np.sqrt(va + vb)
            if se > 0:
                dof = (va + vb)**2 / (va**2/(len(a)-1) + vb**2/(len(b)-1))
                margin = stats.t.ppf(0.975, dof) * se
                pvalue = 2 * stats.t.sf(abs(delta/se), dof)
            else:
                margin, pvalue = 0.0, (1.0 if delta == 0 else 0.0)
            rows.append({"Campaign": arm, "Control": arms[0], "Outcome": name,
                         "Campaign_Mean": a.mean()*scale, "Control_Mean": b.mean()*scale,
                         "Effect": delta*scale, "CI95_Lower_Unadjusted": (delta-margin)*scale,
                         "CI95_Upper_Unadjusted": (delta+margin)*scale, "Unit": unit,
                         "Relative_Lift_Pct": 100*delta/b.mean() if b.mean() != 0 else np.nan,
                         "P_Value": pvalue,
                         "Estimated_Increment_Per_1000_Assigned": 1000*delta})
    effects = pd.DataFrame(rows)
    effects["P_Value_Holm"] = multipletests(effects.P_Value, method="holm")[1]
    effects["Evidence_At_5pct_Holm"] = np.select(
        [(effects.P_Value_Holm < .05) & (effects.Effect > 0),
         (effects.P_Value_Holm < .05) & (effects.Effect < 0)],
        ["Increase", "Decrease"], default="Inconclusive")
    return kpi, effects


def plot_experiment(kpi, effects, label):
    for col, title, ylabel in [
        ("Visit_Rate_Pct", "Observed website visit rate", "Assigned customers visiting (%)"),
        ("Conversion_Rate_Pct", "Observed purchase conversion rate", "Assigned customers purchasing (%)"),
        ("Revenue_Per_Assigned_Customer", "Observed revenue per assigned customer", str(kpi.Currency.iloc[0])),
        ("Revenue_Per_Purchaser", "Average observed spending per purchasing customer", str(kpi.Currency.iloc[0])),
        ("Total_Revenue", "Observed total revenue", str(kpi.Currency.iloc[0]))]:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        kpi[col].plot.bar(ax=ax, rot=0, color=["gray", "steelblue", "seagreen"][:len(kpi)])
        ax.set_title(f"{title} by campaign group ({label})"); ax.set_ylabel(ylabel); ax.set_xlabel("Assignment group")
        show()
    for outcome, subset in effects.groupby("Outcome", sort=False):
        fig, ax = plt.subplots(figsize=(10, 3.5))
        y = np.arange(len(subset))
        effect = subset.Effect.to_numpy()
        ax.errorbar(effect, y, xerr=np.maximum(0, np.vstack([effect-subset.CI95_Lower_Unadjusted.to_numpy(),
                    subset.CI95_Upper_Unadjusted.to_numpy()-effect])), fmt="o", capsize=5)
        ax.axvline(0, color="gray", linestyle="--")
        ax.set_yticks(y); ax.set_yticklabels(subset.Campaign); ax.set_xlabel(subset.Unit.iloc[0])
        ax.set_title(f"{outcome} effect versus control ({label}, unadjusted 95% confidence interval)")
        show()


external_status = "Not completed"
policy_status = "Not tested: no same-website randomized policy trial supplied"
validation_rows = []
try:
    campaign, campaign_source = load_hillstrom()
    campaign_kpi, campaign_effects = experiment_results(campaign, "segment",
        ["No E-Mail", "Mens E-Mail", "Womens E-Mail"], "USD")
    print("Real campaign dataset:", campaign_source, "| customers:", len(campaign))
    print("\nACTUAL CAMPAIGN BUSINESS METRICS (observed outcomes):"); display(campaign_kpi.round(4))
    print("\nCAMPAIGN EFFECTS VS CONTROL (statistical validation):"); display(campaign_effects.round(5))
    plot_experiment(campaign_kpi, campaign_effects, "Hillstrom email experiment")
    campaign_kpi.to_csv(f"{OUT}/18_real_campaign_kpis.csv")
    campaign_effects.to_csv(f"{OUT}/19_real_campaign_effects.csv", index=False)
    # Report evidence-driven recommendations for THIS retailer experiment, not the traffic dataset.
    evidence_rows = []
    for arm in campaign_kpi.index:
        k = campaign_kpi.loc[arm]
        note(f"Observed {arm}: {int(k.Customers):,} assigned, {int(k.Visitors):,} visitors, "
             f"{int(k.Purchasers):,} purchasers, purchase rate {k.Conversion_Rate_Pct:.3f}%, "
             f"total spending USD {k.Total_Revenue:,.2f}, spending per purchaser USD {k.Revenue_Per_Purchaser:.2f}.")
        if arm == "No E-Mail":
            continue
        subset = campaign_effects.loc[campaign_effects.Campaign.eq(arm)].set_index("Outcome")
        visit_effect = subset.loc["Visit rate"]
        purchase_effect = subset.loc["Purchase conversion"]
        revenue_effect = subset.loc["Revenue per assigned customer"]
        positive = (purchase_effect.Evidence_At_5pct_Holm == "Increase" and
                    revenue_effect.Evidence_At_5pct_Holm == "Increase")
        recommendation = ("Evidence supports this email in the historical experiment; test locally before deployment."
                          if positive else "Do not claim a reliable joint purchase and revenue gain; further testing required.")
        evidence_rows.append({"Campaign": arm, "Observed_Visit_Rate_Pct": k.Visit_Rate_Pct,
                              "Observed_Purchase_Rate_Pct": k.Conversion_Rate_Pct,
                              "Observed_Revenue_USD": k.Total_Revenue,
                              "Observed_Spend_Per_Purchaser_USD": k.Revenue_Per_Purchaser,
                              "Visit_Lift_Pct_vs_Control": visit_effect.Relative_Lift_Pct,
                              "Purchase_Lift_Pct_vs_Control": purchase_effect.Relative_Lift_Pct,
                              "Incremental_Revenue_Per_Customer_USD": revenue_effect.Effect,
                              "Recommendation": recommendation,
                              "Scope": "Hillstrom external retailer; not the traffic forecasting website"})
    evidence = pd.DataFrame(evidence_rows)
    print("\nEVIDENCE-BASED CAMPAIGN RECOMMENDATIONS:"); display(evidence.round(4)); evidence.to_csv(f"{OUT}/24_evidence_based_campaign_recommendations.csv", index=False)
    pd.DataFrame([{"Dataset": "Hillstrom MineThatData email experiment", "Reference": HILLSTROM_REFERENCE,
                   "Data_Source": campaign_source, "Rows": len(campaign), "Currency": "USD",
                   "Outcome_Window_Days": 14, "Scope": "Independent randomized email experiment"}]).to_csv(
        f"{OUT}/25_campaign_data_provenance.csv", index=False)
    external_status = "Completed: randomized external experiment analysed"
    note(f"Real campaign evidence: Hillstrom (2008), {len(campaign):,} customers; 14-day outcomes; source: {campaign_source}.")
    for row in campaign_effects.itertuples(index=False):
        note(f"{row.Campaign} | {row.Outcome}: {row.Effect:+.4f} {row.Unit} versus {row.Control}; "
             f"unadjusted 95% CI [{row.CI95_Lower_Unadjusted:.4f}, {row.CI95_Upper_Unadjusted:.4f}]; "
             f"Holm-adjusted p={row.P_Value_Holm:.5g}; {row.Evidence_At_5pct_Holm}.")
except Exception as exc:
    external_status = f"Not completed: {type(exc).__name__}: {exc}"
    note(external_status)

# Optional actual deployment validation, only if a genuine randomized trial was collected.
# Expected CSV: customer_id, group, visit, conversion, spend; group = business_as_usual or forecast_guided.
# Each assigned customer must be present once, with outcomes measured over the same fixed period.
# Set POLICY_TRIAL_RANDOMIZED=True ONLY when independent random assignment and same-website deployment are documented.
if POLICY_TRIAL_CSV_PATH:
    try:
        if not POLICY_TRIAL_RANDOMIZED:
            raise ValueError("Independent randomized assignment has not been confirmed; causal policy analysis withheld.")
        trial = pd.read_csv(POLICY_TRIAL_CSV_PATH)
        trial.columns = trial.columns.astype(str).str.strip().str.lower()
        if "customer_id" not in trial or trial.customer_id.isna().any() or trial.customer_id.duplicated().any():
            raise ValueError("Unique, nonmissing customer_id required (one independent assignment per customer).")
        trial = validate_experiment(trial, ["business_as_usual", "forecast_guided"], "group")
        trial_kpi, trial_effects = experiment_results(trial, "group", ["business_as_usual", "forecast_guided"], POLICY_TRIAL_CURRENCY)
        display(trial_kpi.round(4)); display(trial_effects.round(5))
        plot_experiment(trial_kpi, trial_effects, "Same-website forecast-guided policy trial")
        trial_kpi.to_csv(f"{OUT}/20_policy_trial_kpis.csv")
        trial_effects.to_csv(f"{OUT}/21_policy_trial_effects.csv", index=False)
        policy_status = "Trial analysed; outcome directions and uncertainty reported (design confirmation is user supplied)"
        for row in trial_effects.itertuples(index=False):
            note(f"Policy trial | {row.Outcome}: {row.Effect:+.4f} {row.Unit}; Holm-adjusted p={row.P_Value_Holm:.5g}; {row.Evidence_At_5pct_Holm}.")
    except Exception as exc:
        policy_status = f"Not completed: {type(exc).__name__}: {exc}"
        note(policy_status)

note("Interpretation: Hillstrom is a separate historical retailer experiment, not the forecasting website. "
     "Its measured campaign effects are not applied to the traffic forecast. No assumed sales, order values or campaign uplift are used. "
     "It does not test high/low-day targeting, discounts, or deployment of the forecasting system. "
     "Only a genuine same-website policy trial can establish such effects; revenue is gross spending, not profit.")
validation_rows.extend([
    {"Area": "External randomized campaign evidence", "Status": external_status, "Source": HILLSTROM_REFERENCE},
    {"Area": "Same-website forecast-guided policy impact", "Status": policy_status, "Source": POLICY_TRIAL_CSV_PATH or "Not supplied"},
    {"Area": "Same-website future revenue forecast", "Status": "Not available: traffic dataset has no transaction data; no assumed values used", "Source": DATA_SOURCE},
])
pd.DataFrame(validation_rows).to_csv(f"{OUT}/22_business_validation_status.csv", index=False)

# =====================================================================================
step(13, "SAVING OUTPUTS", "Build ONE master CSV (backtest + future, day by day), plus data dictionary, detailed CSVs "
     "and text summary. Everything is zipped and downloaded. No PNG images are saved.")
# =====================================================================================
# Unified backtest + future file, in addition to the detailed individual CSVs.
bt_out = bt.rename(columns={"Actual": "Actual_Visits", **{m: f"Forecast_{m}" for m in MODELS}}).copy()
bt_out.insert(1, "Period", "BACKTEST")
bt_out["Best_Model"] = best
bt_out["Predicted_Visits"] = bt[best]
bt_out["Best_Model_Error_Visits"] = bt[f"Error_{best}"]
bt_out["Best_Model_Abs_Pct_Error"] = bt[f"APE%_{best}"]
fut_out = fc.reset_index()
fut_out.insert(1, "Period", "FUTURE FORECAST")
combined = pd.concat([bt_out, fut_out], ignore_index=True, sort=False)
combined.round(2).to_csv(f"{OUT}/17_all_results_combined.csv", index=False)

bt_out = pd.DataFrame({
    "Date": bt["Date"], "Period": "BACKTEST (past test days)", "Day_Name": bt["Day_Name"],
    "Backtest_Fold": bt["Fold"], "Days_Ahead_In_Fold": bt["Horizon_Day"], "Actual_Visits": bt["Actual"],
    "Pred_Naive": bt["Naive"], "Pred_ARIMA": bt["ARIMA"], "Pred_SARIMA": bt["SARIMA"],
    "Pred_LSTM": bt["LSTM"], "Pred_Ensemble": bt["Ensemble"], "Best_Model": best,
    "Best_Model_Prediction": bt[best], "Best_Model_Error_Visits": bt[f"Error_{best}"],
    "Best_Model_Abs_Pct_Error": bt[f"APE%_{best}"]})
fut_out = fc.reset_index().rename(columns={"Forecast_ARIMA": "Pred_ARIMA", "Forecast_SARIMA": "Pred_SARIMA",
                                           "Forecast_LSTM": "Pred_LSTM", "Forecast_Ensemble": "Pred_Ensemble",
                                           "Predicted_Visits": "Best_Model_Prediction"})
fut_out.insert(1, "Period", "FUTURE FORECAST")
master = pd.concat([bt_out, fut_out], ignore_index=True, sort=False)
cols = ["Date", "Period", "Day_Name", "ISO_Week", "Month", "Is_Weekend", "Backtest_Fold", "Days_Ahead_In_Fold",
        "Actual_Visits", "Pred_Naive", "Pred_ARIMA", "Pred_SARIMA", "Pred_LSTM", "Pred_Ensemble",
        "Best_Model", "Best_Model_Prediction", "Lower_90", "Upper_90", "SARIMA_Lower_95", "SARIMA_Upper_95",
        "Best_Model_Error_Visits", "Best_Model_Abs_Pct_Error", "Traffic_Level", "Vs_Same_Weekday_Avg_Pct",
        "Recommended_Action"]
master = master[[c for c in cols if c in master.columns]].round(2)
master.to_csv(f"{OUT}/00_ALL_RESULTS_one_file.csv", index=False)
print(f"Master CSV: {len(master)} rows ({len(bt_out)} backtest + {len(fut_out)} future), {master.shape[1]} columns.")

dd = [("00_ALL_RESULTS_one_file.csv", "Period", "BACKTEST = past test days used to check models; FUTURE FORECAST = days ahead"),
      ("00_ALL_RESULTS_one_file.csv", "Actual_Visits", "Real visitors (empty for future days)"),
      ("00_ALL_RESULTS_one_file.csv", "Pred_<model>", "Each model's predicted visitors"),
      ("00_ALL_RESULTS_one_file.csv", "Best_Model_Prediction", "Prediction from the best model (use for decisions)"),
      ("00_ALL_RESULTS_one_file.csv", "Lower_90 / Upper_90", "Approximate empirical range for future days (from pooled backtest errors; coverage not guaranteed)"),
      ("00_ALL_RESULTS_one_file.csv", "SARIMA_Lower_95 / Upper_95", "SARIMA's statistical 95% interval (future days)"),
      ("00_ALL_RESULTS_one_file.csv", "Best_Model_Error_Visits", "Predicted - Actual (+ = over-forecast, - = under-forecast)"),
      ("00_ALL_RESULTS_one_file.csv", "Best_Model_Abs_Pct_Error", "Absolute % error for that day"),
      ("00_ALL_RESULTS_one_file.csv", "Traffic_Level", "High (top 25% of last year), Low (bottom 25%), else Normal"),
      ("00_ALL_RESULTS_one_file.csv", "Vs_Same_Weekday_Avg_Pct", "% above/below last year's average for that weekday"),
      ("00_ALL_RESULTS_one_file.csv", "Recommended_Action", "Suggested marketing action"),
      ("04_arima_grid_search.csv", "p, d, q, AIC, BIC", "Every ARIMA combination tested; lowest AIC wins"),
      ("05_sarima_grid_search.csv", "p, d, q, P, D, Q, m, AIC", "Every SARIMA combination tested; lowest AIC wins"),
      ("06_backtest_predictions_detailed.csv", "Error_<model> / APE%_<model>", "Per-day error and absolute % error for every model"),
      ("07_model_comparison.csv", "MAE, RMSE, MAPE, sMAPE, R2, Bias, Within +-10%", "Overall accuracy of each model"),
      ("08_metrics_per_fold.csv", "Fold metrics", "Accuracy of each model in each backtest fold"),
      ("09_error_by_forecast_horizon.csv", "Horizon_Day", "Average % error by how many days ahead"),
      ("10_error_by_weekday.csv", "Weekday error", "Average % error by day of week"),
      ("12-15_insights_*.csv", "Insight tables", "Weekday, monthly, yearly and engagement patterns")]
dd.extend([
    ("18_real_campaign_kpis.csv", "Visit_Rate_Pct / Conversion_Rate_Pct", "Observed shares of assigned customers visiting / purchasing within 14 days"),
    ("18_real_campaign_kpis.csv", "Total_Revenue / Revenue_Per_Assigned_Customer", "Observed USD spending and mean spending across all assigned customers"),
    ("19_real_campaign_effects.csv", "Effect / Unit", "Treatment minus control; percentage points for rates, USD for spending"),
    ("19_real_campaign_effects.csv", "CI95_Lower_Unadjusted / CI95_Upper_Unadjusted", "Individual Welch approximate 95% confidence interval; not simultaneous"),
    ("19_real_campaign_effects.csv", "P_Value_Holm", "Holm adjusted across the six outcome comparisons"),
    ("19_real_campaign_effects.csv", "Estimated_Increment_Per_1000_Assigned", "Scaled difference in visits, purchasers or revenue per 1000 assigned customers; not an observed total"),
    ("20_policy_trial_kpis.csv / 21_policy_trial_effects.csv", "All", "Optional user-supplied randomized same-site policy trial; same definitions as campaign files"),
    ("22_business_validation_status.csv", "Status", "Separates external campaign evidence and same-site evidence; no unsupported sales forecasts"),
    ("23_execution_checks.csv", "Passed", "Runtime structural and numerical checks; not proof of forecast accuracy or causal impact"),
    ("18_real_campaign_kpis.csv", "Revenue_Per_Purchaser", "Observed total spending divided by purchasing customers; not average order value because order counts are unavailable"),
    ("18_real_campaign_kpis.csv", "Purchase_Rate_Among_Visitors_Pct", "Descriptive share of visiting customers who also purchased; not a randomized causal contrast"),
    ("24_evidence_based_campaign_recommendations.csv", "Visit_Lift_Pct_vs_Control / Purchase_Lift_Pct_vs_Control", "Measured relative differences in outcome rates versus randomized no-email control"),
    ("25_campaign_data_provenance.csv", "Data_Source", "Actual campaign dataset location and outcome period"),
])
pd.DataFrame(dd, columns=["File", "Column", "Meaning"]).to_csv(f"{OUT}/00_DATA_DICTIONARY.csv", index=False)
# Runtime verification: report real checks rather than asserting unexecuted success.
checks = [
    ("Backtest row count", len(bt) == HORIZON * N_FOLDS),
    ("Backtest dates unique and ordered", bt.Date.is_unique and bt.Date.is_monotonic_increasing),
    ("Fold sizes", len(bt.groupby("Fold")) == N_FOLDS and bool(bt.groupby("Fold").size().eq(HORIZON).all())),
    ("All five models evaluated", set(res.index) == set(MODELS)),
    ("Finite backtest predictions", bool(np.isfinite(bt[MODELS].to_numpy(float)).all())),
    ("Forecast date count and continuity", len(fc) == FUTURE_DAYS and fc.index.equals(future_idx)),
    ("Forecast dates follow history", fc.index.min() > series.index.max()),
    ("Finite future predictions", bool(np.isfinite(fc[["Forecast_ARIMA", "Forecast_SARIMA", "Forecast_LSTM", "Forecast_Ensemble"]].to_numpy(float)).all())),
    ("Nonnegative forecast", bool(fc.Predicted_Visits.ge(0).all())),
    ("Ordered uncertainty bounds", bool(fc.Lower_90.le(fc.Upper_90).all())),
    ("Combined CSV row count", len(combined) == len(bt) + len(fc)),
    ("Required core CSVs present", all((Path(OUT)/name).is_file() for name in ["02_cleaned_data.csv", "06_backtest_predictions_detailed.csv", "07_model_comparison.csv", "11_future_forecast_detailed.csv", "17_all_results_combined.csv", "22_business_validation_status.csv"])),
    ("No image files generated in export folder", not any(p.suffix.lower() in {".png", ".jpg", ".jpeg", ".svg"} for p in Path(OUT).iterdir())),
]
execution_checks = pd.DataFrame(checks, columns=["Check", "Passed"])
execution_checks.to_csv(f"{OUT}/23_execution_checks.csv", index=False)
display(execution_checks)
note(f"Core runtime checks passed: {int(execution_checks.Passed.sum())}/{len(execution_checks)}. "
     "Campaign and policy validation have separate statuses; ZIP integrity is checked after writing.")
with open(f"{OUT}/16_project_summary.txt", "w") as f:
    f.write(f"WEBSITE TRAFFIC FORECASTING - SUMMARY\nDataset: {DATASET_SLUG} | Target: {TARGET} | Days: {len(series)}\n"
            f"Test: {N_FOLDS} folds x {HORIZON} days = {TEST_DAYS} days\nARIMA {best_arima} | SARIMA {best_sarima}\n\n")
    f.write("\n".join(summary))
    f.write("\n\nLimitations: best candidate selected on the backtest; no independent post-selection holdout. Empirical uncertainty uses pooled backtest errors. No assumed business parameters or synthetic traffic are used. The traffic dataset lacks sales outcomes; external randomized campaign effects are not evidence of same-site forecast-driven sales improvement.")
zip_path = os.path.join(OUT, "traffic_forecast_results.zip")
export_files = sorted(x for x in Path(OUT).iterdir() if x.is_file() and x.suffix.lower() in {".csv", ".txt"})
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for path in export_files:
        archive.write(path, arcname=path.name)
with zipfile.ZipFile(zip_path) as archive:
    assert all(Path(name).suffix.lower() in {".csv", ".txt"} for name in archive.namelist())
    assert archive.testzip() is None, "ZIP integrity check failed"
    print("Files included in ZIP (no images):")
    for name in archive.namelist():
        print("  -", name)
print(f"\nTotal runtime: {(time.time()-START_TIME)/60:.1f} minutes")
print("Core execution status:", "PASSED" if execution_checks.Passed.all() else "CHECKS FAILED - inspect 23_execution_checks.csv")
print("External campaign validation:", external_status)
if not external_status.startswith("Completed:"):
    print("REAL BUSINESS RESULTS UNAVAILABLE: provide the authentic Hillstrom CSV and rerun; no results are fabricated.")
print("Same-site policy validation:", policy_status)
with open(zip_path, "rb") as _zip_file:
    st.download_button("Download all results (ZIP)", data=_zip_file.read(),
                       file_name="traffic_forecast_results.zip", mime="application/zip")