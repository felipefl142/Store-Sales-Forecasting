"""
Demand Forecasting Dashboard — Store Sales (Favorita)
Run: streamlit run app/streamlit_dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import joblib

# --- Page config ---
st.set_page_config(
    page_title="Demand Forecasting Dashboard",
    page_icon="📈",
    layout="wide",
)

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
FIG_DIR = os.path.join(BASE_DIR, "figures")


# --- Helper functions ---
def calc_mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


def calc_rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def calc_rmsle(y_true, y_pred):
    y_pred_clipped = np.maximum(y_pred, 0)
    return np.sqrt(np.mean((np.log1p(y_pred_clipped) - np.log1p(y_true)) ** 2))


# --- Data loading (cached) ---
@st.cache_data
def load_predictions():
    path = os.path.join(PROCESSED_DIR, "ml_predictions.parquet")
    if not os.path.exists(path):
        return None
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data
def load_full_features():
    path = os.path.join(PROCESSED_DIR, "full_features.parquet")
    if not os.path.exists(path):
        return None
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_resource
def load_model(name):
    path = os.path.join(MODEL_DIR, f"{name}.joblib")
    if not os.path.exists(path):
        return None
    return joblib.load(path)


# --- Main app ---
st.title("📈 Demand Forecasting Dashboard")
st.markdown("**Store Sales — Time Series Forecasting (Corporacion Favorita)**")

predictions = load_predictions()
full_data = load_full_features()

if predictions is None:
    st.warning(
        "No prediction data found. Please run notebooks 01-05 first to generate "
        "the processed data and model predictions."
    )
    st.info(
        f"Expected file: `{os.path.join(PROCESSED_DIR, 'ml_predictions.parquet')}`"
    )
    st.stop()

# --- Sidebar filters ---
st.sidebar.header("Filters")

families = sorted(predictions["family"].unique())
selected_family = st.sidebar.selectbox("Product Family", families, index=0)

stores = sorted(predictions["store_nbr"].unique())
selected_store = st.sidebar.selectbox("Store Number", stores, index=0)

model_options = {
    "Random Forest": "rf_pred",
    "XGBoost": "xgb_pred",
    "LightGBM": "lgb_pred",
}
selected_model = st.sidebar.selectbox("Model", list(model_options.keys()), index=2)
pred_col = model_options[selected_model]

# --- Filter data ---
mask = (predictions["family"] == selected_family) & (
    predictions["store_nbr"] == selected_store
)
filtered = predictions[mask].sort_values("date").copy()

if filtered.empty:
    st.warning(f"No data for Store {selected_store}, {selected_family}")
    st.stop()

# --- Metrics row ---
st.markdown("---")
st.subheader("Validation Metrics")
col1, col2, col3, col4 = st.columns(4)

actual = filtered["actual"].values
pred = filtered[pred_col].values

with col1:
    st.metric("MAE", f"{calc_mae(actual, pred):.2f}")
with col2:
    st.metric("RMSE", f"{calc_rmse(actual, pred):.2f}")
with col3:
    st.metric("RMSLE", f"{calc_rmsle(actual, pred):.4f}")
with col4:
    st.metric("Avg Daily Sales", f"{actual.mean():.0f}")

# --- Time series chart ---
st.markdown("---")
st.subheader(f"Sales Forecast — Store {selected_store}, {selected_family}")

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(filtered["date"], actual, "k-o", label="Actual", linewidth=2, markersize=4)
ax.plot(
    filtered["date"],
    pred,
    "r--s",
    label=f"{selected_model} Prediction",
    linewidth=1.5,
    markersize=4,
    alpha=0.8,
)
ax.fill_between(
    filtered["date"], actual, pred, alpha=0.15, color="red", label="Error"
)
ax.set_xlabel("Date")
ax.set_ylabel("Sales")
ax.legend()
ax.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
st.pyplot(fig)
plt.close()

# --- Model comparison for selected store-family ---
st.markdown("---")
st.subheader("Model Comparison (Selected Store-Family)")

comparison_data = []
for model_name, col in model_options.items():
    p = filtered[col].values
    comparison_data.append(
        {
            "Model": model_name,
            "MAE": calc_mae(actual, p),
            "RMSE": calc_rmse(actual, p),
            "RMSLE": calc_rmsle(actual, p),
        }
    )

comp_df = pd.DataFrame(comparison_data).sort_values("RMSLE")
st.dataframe(comp_df.style.highlight_min(subset=["MAE", "RMSE", "RMSLE"]), hide_index=True)

# --- Feature importance ---
st.markdown("---")
st.subheader("Feature Importance")

feature_cols_path = os.path.join(MODEL_DIR, "feature_cols.joblib")
model_key = selected_model.lower().replace(" ", "_")
model_obj = load_model(model_key)

if model_obj is not None and os.path.exists(feature_cols_path):
    feature_cols = joblib.load(feature_cols_path)
    importances = model_obj.feature_importances_
    importance_df = (
        pd.DataFrame({"Feature": feature_cols, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(15)
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(
        importance_df["Feature"][::-1],
        importance_df["Importance"][::-1],
        color="#e74c3c",
    )
    ax.set_xlabel("Importance")
    ax.set_title(f"{selected_model} — Top 15 Features")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
else:
    st.info("Feature importance not available. Run notebook 05 to generate models.")

# --- Global metrics ---
st.markdown("---")
st.subheader("Global Model Performance (All Store-Family Combinations)")

global_metrics = []
for model_name, col in model_options.items():
    a = predictions["actual"].values
    p = predictions[col].values
    global_metrics.append(
        {
            "Model": model_name,
            "MAE": calc_mae(a, p),
            "RMSE": calc_rmse(a, p),
            "RMSLE": calc_rmsle(a, p),
        }
    )

global_df = pd.DataFrame(global_metrics).sort_values("RMSLE")
st.dataframe(global_df.style.highlight_min(subset=["MAE", "RMSE", "RMSLE"]), hide_index=True)

# --- Footer ---
st.markdown("---")
st.caption(
    "Built with Streamlit | Data: Kaggle Store Sales - Time Series Forecasting"
)
