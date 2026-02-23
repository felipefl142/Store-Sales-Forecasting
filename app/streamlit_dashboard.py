"""
Demand Forecasting Dashboard — Store Sales (Favorita)
Run: streamlit run app/streamlit_dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
MODEL_DIR = os.path.join(BASE_DIR, "models")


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
def load_full_features():
    path = os.path.join(PROCESSED_DIR, "full_features.parquet")
    if not os.path.exists(path):
        return None
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data
def load_ensemble_predictions():
    path = os.path.join(PROCESSED_DIR, "ensemble_predictions_040402.parquet")
    if not os.path.exists(path):
        return None
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data
def load_test_predictions():
    """Load test-period predictions (Aug 16-31) by joining submission with test.csv."""
    sub_path = os.path.join(BASE_DIR, "submissions", "submission-test.csv")
    test_path = os.path.join(RAW_DIR, "test.csv")
    if not os.path.exists(sub_path) or not os.path.exists(test_path):
        return None
    sub = pd.read_csv(sub_path)
    test = pd.read_csv(test_path, parse_dates=["date"])
    df = test.merge(sub, on="id", how="left")
    df = df[["date", "store_nbr", "family", "sales"]].rename(
        columns={"sales": "ensemble_pred"}
    )
    return df


@st.cache_data
def load_stores():
    path = os.path.join(RAW_DIR, "stores.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


@st.cache_data
def load_oil():
    path = os.path.join(RAW_DIR, "oil.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, parse_dates=["date"])
    df["dcoilwtico"] = df["dcoilwtico"].ffill().bfill()
    return df


@st.cache_data
def load_transactions():
    path = os.path.join(RAW_DIR, "transactions.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, parse_dates=["date"])


@st.cache_resource
def load_model(name):
    path = os.path.join(MODEL_DIR, f"{name}.joblib")
    if not os.path.exists(path):
        return None
    return joblib.load(path)


# --- Load data ---
full_data = load_full_features()
ensemble_preds = load_ensemble_predictions()
test_preds = load_test_predictions()
stores = load_stores()

if full_data is None:
    st.warning(
        "No data found. Please run notebooks 01-02 first to generate "
        "`data/processed/full_features.parquet`."
    )
    st.stop()

# --- Title ---
st.title("📈 Demand Forecasting Dashboard")
st.markdown("**Store Sales — Time Series Forecasting (Corporacion Favorita)**")

# --- Sidebar filters ---
st.sidebar.header("Filters")

all_families = sorted(full_data["family"].unique())
all_stores = sorted(full_data["store_nbr"].unique())

selected_families = st.sidebar.multiselect(
    "Product Family", all_families, default=all_families, key="family_filter"
)
if not selected_families:
    selected_families = all_families

selected_stores = st.sidebar.multiselect(
    "Store Number",
    all_stores,
    default=all_stores,
    key="store_filter",
)
if not selected_stores:
    selected_stores = all_stores

min_date = full_data["date"].min().date()
max_date = full_data["date"].max().date()
date_range = st.sidebar.date_input(
    "Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
    key="date_range",
)
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

# --- Apply sidebar filters to full data ---
mask = (
    full_data["family"].isin(selected_families)
    & full_data["store_nbr"].isin(selected_stores)
    & (full_data["date"].dt.date >= start_date)
    & (full_data["date"].dt.date <= end_date)
)
filtered_data = full_data[mask]

# --- Tabs ---
tab_eda, tab_timeseries, tab_forecast = st.tabs(
    ["Exploratory Data Analysis", "Sales Time Series", "Forecasting"]
)

# ============================================================================
# TAB 1: EDA
# ============================================================================
with tab_eda:
    st.header("Exploratory Data Analysis")

    if filtered_data.empty:
        st.warning("No data for the selected filters.")
    else:
        # --- Sales Distribution ---
        with st.expander("Sales Distribution", expanded=True):
            col1, col2, col3, col4 = st.columns(4)
            sales = filtered_data["sales"]
            with col1:
                st.metric("Total Records", f"{len(sales):,.0f}")
            with col2:
                st.metric("Zero-Sales %", f"{(sales == 0).mean() * 100:.1f}%")
            with col3:
                st.metric("Median Sales", f"{sales.median():.1f}")
            with col4:
                st.metric("Skewness", f"{sales.skew():.2f}")

            c1, c2 = st.columns(2)
            with c1:
                # Sample for performance (histogram on millions of rows is slow)
                sample = sales.sample(min(100_000, len(sales)), random_state=42)
                fig = px.histogram(
                    sample,
                    nbins=100,
                    title="Raw Sales Distribution",
                    labels={"value": "Sales", "count": "Frequency"},
                )
                fig.update_layout(showlegend=False, height=350)
                st.plotly_chart(fig, width="stretch")
            with c2:
                log_sales = np.log1p(sample)
                fig = px.histogram(
                    log_sales,
                    nbins=100,
                    title="Log(1+Sales) Distribution",
                    labels={"value": "log1p(Sales)", "count": "Frequency"},
                )
                fig.update_layout(showlegend=False, height=350)
                st.plotly_chart(fig, width="stretch")

        # --- Sales by Product Family ---
        with st.expander("Sales by Product Family"):
            family_avg = (
                filtered_data.groupby("family")["sales"]
                .mean()
                .sort_values()
                .reset_index()
            )
            family_avg.columns = ["Family", "Avg Daily Sales"]
            fig = px.bar(
                family_avg,
                x="Avg Daily Sales",
                y="Family",
                orientation="h",
                title="Average Daily Sales by Product Family",
                height=700,
            )
            fig.update_layout(yaxis=dict(dtick=1))
            st.plotly_chart(fig, width="stretch")

        # --- Daily Sales Over Time ---
        with st.expander("Daily Sales Over Time"):
            daily_sales = (
                filtered_data.groupby("date")["sales"].sum().reset_index()
            )
            daily_sales.columns = ["Date", "Total Sales"]
            fig = px.line(
                daily_sales,
                x="Date",
                y="Total Sales",
                title="Total Daily Sales Over Time",
            )
            # Earthquake marker
            fig.add_vline(
                x=pd.Timestamp("2016-04-16"),
                line_dash="dash",
                line_color="red",
            )
            fig.add_annotation(
                x=pd.Timestamp("2016-04-16"),
                y=1,
                yref="paper",
                text="Earthquake",
                showarrow=False,
                xanchor="left",
            )
            fig.update_xaxes(rangeslider_visible=True)
            fig.update_layout(height=450)
            st.plotly_chart(fig, width="stretch")

        # --- Day-of-Week Pattern ---
        with st.expander("Day-of-Week Pattern"):
            dow_data = filtered_data[filtered_data["sales"] > 0].copy()
            dow_data["day_name"] = dow_data["date"].dt.day_name()
            day_order = [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            ]
            # Aggregate per date+day for box plot
            dow_agg = (
                dow_data.groupby(["date", "day_name"])["sales"]
                .sum()
                .reset_index()
            )
            fig = px.box(
                dow_agg,
                x="day_name",
                y="sales",
                category_orders={"day_name": day_order},
                title="Sales Distribution by Day of Week (non-zero sales)",
                labels={"day_name": "Day", "sales": "Total Sales"},
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, width="stretch")

        # --- Monthly Patterns ---
        with st.expander("Monthly Patterns"):
            c1, c2 = st.columns(2)
            with c1:
                monthly_avg = (
                    filtered_data.groupby(filtered_data["date"].dt.month)["sales"]
                    .mean()
                    .reset_index()
                )
                monthly_avg.columns = ["Month", "Avg Sales"]
                fig = px.bar(
                    monthly_avg,
                    x="Month",
                    y="Avg Sales",
                    title="Average Sales by Month",
                )
                fig.update_xaxes(dtick=1)
                fig.update_layout(height=350)
                st.plotly_chart(fig, width="stretch")
            with c2:
                yoy = filtered_data.copy()
                yoy["year"] = yoy["date"].dt.year
                yoy["month"] = yoy["date"].dt.month
                yoy_agg = (
                    yoy.groupby(["year", "month"])["sales"].sum().reset_index()
                )
                fig = px.line(
                    yoy_agg,
                    x="month",
                    y="sales",
                    color="year",
                    title="Year-over-Year Monthly Sales",
                    labels={"month": "Month", "sales": "Total Sales"},
                )
                fig.update_xaxes(dtick=1)
                fig.update_layout(height=350)
                st.plotly_chart(fig, width="stretch")

        # --- Oil Price Correlation ---
        with st.expander("Oil Price vs Sales"):
            oil = load_oil()
            if oil is not None:
                daily_total = (
                    filtered_data.groupby("date")["sales"].sum().reset_index()
                )
                merged = daily_total.merge(oil, on="date", how="inner")
                corr = merged["sales"].corr(merged["dcoilwtico"])
                fig = px.scatter(
                    merged,
                    x="dcoilwtico",
                    y="sales",
                    opacity=0.3,
                    title=f"Oil Price vs Total Sales (Pearson r = {corr:.3f})",
                    labels={"dcoilwtico": "Oil Price (WTI)", "sales": "Total Sales"},
                    trendline="ols",
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, width="stretch")
            else:
                st.info("Oil price data not available.")

        # --- Holiday Impact ---
        with st.expander("Holiday Impact"):
            if "is_holiday" in filtered_data.columns:
                hol_avg = (
                    filtered_data.groupby("is_holiday")["sales"]
                    .mean()
                    .reset_index()
                )
                hol_avg["is_holiday"] = hol_avg["is_holiday"].map(
                    {0: "Non-Holiday", 1: "Holiday"}
                )
                fig = px.bar(
                    hol_avg,
                    x="is_holiday",
                    y="sales",
                    title="Average Sales: Holiday vs Non-Holiday",
                    labels={"is_holiday": "", "sales": "Avg Sales"},
                    color="is_holiday",
                )
                fig.update_layout(height=350, showlegend=False)
                st.plotly_chart(fig, width="stretch")

        # --- Store Analysis ---
        with st.expander("Store Analysis"):
            if stores is not None and "type" in filtered_data.columns:
                c1, c2, c3 = st.columns(3)
                with c1:
                    type_avg = (
                        filtered_data.groupby("type")["sales"]
                        .mean()
                        .reset_index()
                        .sort_values("type")
                    )
                    fig = px.bar(
                        type_avg,
                        x="type",
                        y="sales",
                        title="Avg Sales by Store Type",
                        labels={"type": "Store Type", "sales": "Avg Sales"},
                        color="type",
                    )
                    fig.update_layout(height=350, showlegend=False)
                    st.plotly_chart(fig, width="stretch")
                with c2:
                    if "city" in filtered_data.columns:
                        city_avg = (
                            filtered_data.groupby("city")["sales"]
                            .mean()
                            .sort_values(ascending=False)
                            .head(10)
                            .reset_index()
                        )
                        fig = px.bar(
                            city_avg,
                            x="sales",
                            y="city",
                            orientation="h",
                            title="Top 10 Cities by Avg Sales",
                            labels={"city": "City", "sales": "Avg Sales"},
                        )
                        fig.update_layout(height=350)
                        st.plotly_chart(fig, width="stretch")
                with c3:
                    if "cluster" in filtered_data.columns:
                        cluster_avg = (
                            filtered_data.groupby("cluster")["sales"]
                            .mean()
                            .sort_values()
                            .reset_index()
                        )
                        fig = px.bar(
                            cluster_avg,
                            x="cluster",
                            y="sales",
                            title="Avg Sales by Cluster",
                            labels={"cluster": "Cluster", "sales": "Avg Sales"},
                        )
                        fig.update_layout(height=350)
                        st.plotly_chart(fig, width="stretch")

# ============================================================================
# TAB 2: SALES TIME SERIES
# ============================================================================
with tab_timeseries:
    st.header("Sales Time Series Explorer")

    if filtered_data.empty:
        st.warning("No data for the selected filters.")
    else:
        # In-tab controls
        c1, c2 = st.columns([2, 1])
        with c1:
            agg_level = st.radio(
                "Aggregation Level",
                ["Total", "By Family", "By Store", "Single Store-Family"],
                horizontal=True,
                key="ts_agg",
            )
        with c2:
            rolling_window = st.selectbox(
                "Rolling Average",
                [None, 7, 14, 28],
                format_func=lambda x: "None" if x is None else f"{x}-day",
                key="ts_rolling",
            )

        # Build time series based on aggregation
        if agg_level == "Total":
            ts = (
                filtered_data.groupby("date")["sales"]
                .sum()
                .reset_index()
            )
            fig = px.line(ts, x="date", y="sales", title="Total Sales")
            if rolling_window:
                ts["rolling"] = ts["sales"].rolling(rolling_window).mean()
                fig.add_scatter(
                    x=ts["date"],
                    y=ts["rolling"],
                    mode="lines",
                    name=f"{rolling_window}-day MA",
                    line=dict(dash="dash", width=2),
                )

        elif agg_level == "By Family":
            ts = (
                filtered_data.groupby(["date", "family"])["sales"]
                .sum()
                .reset_index()
            )
            fig = px.line(
                ts, x="date", y="sales", color="family", title="Sales by Family"
            )

        elif agg_level == "By Store":
            ts = (
                filtered_data.groupby(["date", "store_nbr"])["sales"]
                .sum()
                .reset_index()
            )
            ts["store_nbr"] = ts["store_nbr"].astype(str)
            fig = px.line(
                ts,
                x="date",
                y="sales",
                color="store_nbr",
                title="Sales by Store",
            )

        else:  # Single Store-Family
            single_family = st.selectbox(
                "Family",
                sorted(filtered_data["family"].unique()),
                key="ts_single_family",
            )
            single_store = st.selectbox(
                "Store",
                sorted(filtered_data["store_nbr"].unique()),
                key="ts_single_store",
            )
            single_mask = (filtered_data["family"] == single_family) & (
                filtered_data["store_nbr"] == single_store
            )
            ts = filtered_data[single_mask][["date", "sales"]].sort_values("date")
            fig = px.line(
                ts,
                x="date",
                y="sales",
                title=f"Store {single_store} — {single_family}",
            )
            if rolling_window:
                ts_sorted = ts.sort_values("date")
                ts_sorted["rolling"] = (
                    ts_sorted["sales"].rolling(rolling_window).mean()
                )
                fig.add_scatter(
                    x=ts_sorted["date"],
                    y=ts_sorted["rolling"],
                    mode="lines",
                    name=f"{rolling_window}-day MA",
                    line=dict(dash="dash", width=2),
                )

        fig.update_xaxes(rangeslider_visible=True)
        fig.update_layout(height=500)
        st.plotly_chart(fig, width="stretch")

        # Summary stats
        if agg_level in ("Total", "Single Store-Family"):
            if "sales" in ts.columns:
                stats = ts["sales"].describe()
                st.dataframe(
                    pd.DataFrame(stats).T.style.format("{:.1f}"),
                    width="stretch",
                )

# ============================================================================
# TAB 3: FORECASTING
# ============================================================================
with tab_forecast:
    st.header("Ensemble Forecasting (0.4 / 0.4 / 0.2)")

    if ensemble_preds is None and test_preds is None:
        st.warning(
            "No predictions found. Please run NB07 and/or NB12 to generate "
            "prediction files."
        )
        st.stop()

    st.info(
        "**Ensemble** = 0.4 x Final XGBoost + 0.4 x Recency-Weighted XGBoost "
        "+ 0.2 x DART XGBoost."
    )

    # --- Period selector ---
    period_options = []
    if ensemble_preds is not None:
        period_options.append("Validation (Aug 1-15, 2017)")
    if test_preds is not None:
        period_options.append("Test Forecast (Aug 16-31, 2017)")

    selected_period = st.radio(
        "Forecast Period",
        period_options,
        horizontal=True,
        key="fc_period",
    )

    is_test_period = selected_period == "Test Forecast (Aug 16-31, 2017)"
    active_preds = test_preds if is_test_period else ensemble_preds

    # --- Aggregation level ---
    agg_options = ["Single Store-Family", "All Stores (by Family)", "All Families (by Store)", "Global (All Stores & Families)"]
    fc_agg = st.radio(
        "Aggregation Level",
        agg_options,
        horizontal=True,
        key="fc_agg",
    )

    # --- Filters (shown when needed) ---
    fc_family = None
    fc_store = None

    if fc_agg == "Single Store-Family":
        fc1, fc2 = st.columns(2)
        with fc1:
            fc_family = st.selectbox(
                "Product Family",
                sorted(active_preds["family"].unique()),
                key="fc_family",
            )
        with fc2:
            fc_store = st.selectbox(
                "Store Number",
                sorted(active_preds["store_nbr"].unique()),
                key="fc_store",
            )
    elif fc_agg == "All Stores (by Family)":
        fc_family = st.selectbox(
            "Product Family",
            sorted(active_preds["family"].unique()),
            key="fc_family_agg",
        )
    elif fc_agg == "All Families (by Store)":
        fc_store = st.selectbox(
            "Store Number",
            sorted(active_preds["store_nbr"].unique()),
            key="fc_store_agg",
        )

    # --- Model selection (validation period has multiple models) ---
    if is_test_period:
        # Only ensemble available for test period
        model_map = {"Ensemble (0.4/0.4/0.2)": "ensemble_pred"}
        selected_models = ["Ensemble (0.4/0.4/0.2)"]
    else:
        model_map = {
            "Ensemble (0.4/0.4/0.2)": "ensemble_pred",
            "Final XGBoost": "final_xgb_pred",
            "Recency-Weighted XGBoost": "weighted_xgb_pred",
            "DART XGBoost": "dart_xgb_pred",
        }
        selected_models = st.multiselect(
            "Models to Display",
            list(model_map.keys()),
            default=["Ensemble (0.4/0.4/0.2)"],
            key="fc_models",
        )

    # --- Build filtered + aggregated data ---
    if fc_agg == "Single Store-Family":
        fc_mask = (active_preds["family"] == fc_family) & (
            active_preds["store_nbr"] == fc_store
        )
        fc_filtered = active_preds[fc_mask].sort_values("date").copy()
        chart_title_suffix = f"Store {fc_store}, {fc_family}"
    elif fc_agg == "All Stores (by Family)":
        fc_mask = active_preds["family"] == fc_family
        subset = active_preds[fc_mask]
        agg_cols = {col: "sum" for col in model_map.values() if col in subset.columns}
        if not is_test_period and "actual" in subset.columns:
            agg_cols["actual"] = "sum"
        fc_filtered = subset.groupby("date", as_index=False).agg(agg_cols).sort_values("date")
        chart_title_suffix = f"All Stores — {fc_family}"
    elif fc_agg == "All Families (by Store)":
        fc_mask = active_preds["store_nbr"] == fc_store
        subset = active_preds[fc_mask]
        agg_cols = {col: "sum" for col in model_map.values() if col in subset.columns}
        if not is_test_period and "actual" in subset.columns:
            agg_cols["actual"] = "sum"
        fc_filtered = subset.groupby("date", as_index=False).agg(agg_cols).sort_values("date")
        chart_title_suffix = f"Store {fc_store} — All Families"
    else:  # Global
        agg_cols = {col: "sum" for col in model_map.values() if col in active_preds.columns}
        if not is_test_period and "actual" in active_preds.columns:
            agg_cols["actual"] = "sum"
        fc_filtered = active_preds.groupby("date", as_index=False).agg(agg_cols).sort_values("date")
        chart_title_suffix = "All Stores & Families"

    if fc_filtered.empty:
        st.warning("No predictions for the selected filters.")
    else:
        has_actual = not is_test_period and "actual" in fc_filtered.columns

        # KPI row
        if has_actual:
            ensemble_vals = fc_filtered["ensemble_pred"].values
            actual = fc_filtered["actual"].values
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                st.metric("MAE", f"{calc_mae(actual, ensemble_vals):.2f}")
            with k2:
                st.metric("RMSE", f"{calc_rmse(actual, ensemble_vals):.2f}")
            with k3:
                st.metric("RMSLE", f"{calc_rmsle(actual, ensemble_vals):.4f}")
            with k4:
                st.metric("Avg Daily Sales", f"{actual.mean():.0f}")
        else:
            ensemble_vals = fc_filtered["ensemble_pred"].values
            k1, k2, k3 = st.columns(3)
            with k1:
                st.metric("Avg Daily Forecast", f"{ensemble_vals.mean():.0f}")
            with k2:
                st.metric("Total Forecast", f"{ensemble_vals.sum():,.0f}")
            with k3:
                st.metric("Forecast Days", f"{len(fc_filtered)}")

        # Main chart
        fig = go.Figure()
        if has_actual:
            fig.add_trace(
                go.Scatter(
                    x=fc_filtered["date"],
                    y=actual,
                    mode="lines+markers",
                    name="Actual",
                    line=dict(color="black", width=2),
                    marker=dict(size=5),
                )
            )

        colors = {
            "Ensemble (0.4/0.4/0.2)": "#e74c3c",
            "Final XGBoost": "#3498db",
            "Recency-Weighted XGBoost": "#2ecc71",
            "DART XGBoost": "#f39c12",
        }
        for model_name in selected_models:
            col = model_map[model_name]
            if col in fc_filtered.columns:
                fig.add_trace(
                    go.Scatter(
                        x=fc_filtered["date"],
                        y=fc_filtered[col],
                        mode="lines+markers",
                        name=model_name,
                        line=dict(
                            color=colors[model_name],
                            width=2 if is_test_period else 1.5,
                            dash="solid" if is_test_period else "dash",
                        ),
                        marker=dict(size=4),
                    )
                )

        # Error fill for ensemble (only when actuals exist)
        if has_actual and "Ensemble (0.4/0.4/0.2)" in selected_models:
            fig.add_trace(
                go.Scatter(
                    x=pd.concat(
                        [fc_filtered["date"], fc_filtered["date"][::-1]]
                    ),
                    y=np.concatenate([actual, ensemble_vals[::-1]]),
                    fill="toself",
                    fillcolor="rgba(231, 76, 60, 0.1)",
                    line=dict(color="rgba(255,255,255,0)"),
                    showlegend=False,
                    name="Error",
                )
            )

        period_label = "Test Forecast" if is_test_period else "Validation"
        fig.update_layout(
            title=f"Sales Forecast ({period_label}) — {chart_title_suffix}",
            xaxis_title="Date",
            yaxis_title="Sales",
            height=450,
            hovermode="x unified",
        )
        st.plotly_chart(fig, width="stretch")

        # --- Validation-only sections ---
        if has_actual and fc_agg == "Single Store-Family":
            # Model comparison table
            st.subheader("Model Comparison (Selected Store-Family)")
            comparison = []
            for model_name, col in model_map.items():
                if col in fc_filtered.columns:
                    p = fc_filtered[col].values
                    comparison.append(
                        {
                            "Model": model_name,
                            "MAE": calc_mae(actual, p),
                            "RMSE": calc_rmse(actual, p),
                            "RMSLE": calc_rmsle(actual, p),
                        }
                    )
            comp_df = pd.DataFrame(comparison).sort_values("RMSLE")
            st.dataframe(
                comp_df.style.highlight_min(subset=["MAE", "RMSE", "RMSLE"]),
                hide_index=True,
                width="stretch",
            )

        if has_actual:
            # Global performance
            with st.expander("Global Model Performance (All Store-Family Combinations)"):
                global_actual = ensemble_preds["actual"].values
                global_comp = []
                for model_name, col in model_map.items():
                    if col in ensemble_preds.columns:
                        p = ensemble_preds[col].values
                        global_comp.append(
                            {
                                "Model": model_name,
                                "MAE": calc_mae(global_actual, p),
                                "RMSE": calc_rmse(global_actual, p),
                                "RMSLE": calc_rmsle(global_actual, p),
                            }
                        )
                global_df = pd.DataFrame(global_comp).sort_values("RMSLE")
                st.dataframe(
                    global_df.style.highlight_min(subset=["MAE", "RMSE", "RMSLE"]),
                    hide_index=True,
                    width="stretch",
                )

                fig = px.bar(
                    global_df,
                    x="Model",
                    y="RMSLE",
                    color="Model",
                    title="Global RMSLE by Model",
                )
                fig.update_layout(height=350, showlegend=False)
                st.plotly_chart(fig, width="stretch")

        # --- Test period: daily breakdown by store or family ---
        if is_test_period and fc_agg in ("All Stores (by Family)", "All Families (by Store)", "Global (All Stores & Families)"):
            with st.expander("Daily Forecast Breakdown"):
                st.dataframe(
                    fc_filtered[["date", "ensemble_pred"]].rename(
                        columns={"ensemble_pred": "Forecasted Sales"}
                    ).style.format({"Forecasted Sales": "{:,.0f}"}),
                    hide_index=True,
                    width="stretch",
                )

        # --- Test period: heatmap by store x date ---
        if is_test_period and fc_agg == "Global (All Stores & Families)":
            with st.expander("Forecast Heatmap (Store x Date)"):
                heatmap_data = test_preds.groupby(
                    ["date", "store_nbr"], as_index=False
                )["ensemble_pred"].sum()
                pivot = heatmap_data.pivot(
                    index="store_nbr", columns="date", values="ensemble_pred"
                )
                fig = px.imshow(
                    pivot,
                    labels=dict(x="Date", y="Store", color="Forecast Sales"),
                    title="Forecasted Sales by Store and Date",
                    aspect="auto",
                    color_continuous_scale="YlOrRd",
                    height=600,
                )
                fig.update_xaxes(dtick=86400000)  # 1 day in ms
                st.plotly_chart(fig, width="stretch")

        if is_test_period and fc_agg == "Global (All Stores & Families)":
            with st.expander("Top Families by Forecasted Sales"):
                family_totals = test_preds.groupby("family", as_index=False)[
                    "ensemble_pred"
                ].sum().sort_values("ensemble_pred", ascending=False)
                family_totals.columns = ["Family", "Total Forecasted Sales"]
                fig = px.bar(
                    family_totals,
                    x="Total Forecasted Sales",
                    y="Family",
                    orientation="h",
                    title="Total Forecasted Sales by Product Family (Aug 16-31)",
                    height=700,
                )
                fig.update_layout(yaxis=dict(dtick=1))
                st.plotly_chart(fig, width="stretch")

        # Feature importance (shown in both periods)
        with st.expander("Feature Importance (Final XGBoost)"):
            model_obj = load_model("xgboost_optimized")
            feat_path = os.path.join(MODEL_DIR, "xgboost_optimized_features.joblib")
            if model_obj is not None and os.path.exists(feat_path):
                feature_cols = joblib.load(feat_path)
                booster = model_obj.get_booster()
                gain_scores = booster.get_score(importance_type="gain")
                imp_df = pd.DataFrame(
                    {
                        "Feature": [
                            feature_cols[int(k.replace("f", ""))]
                            for k in gain_scores.keys()
                        ],
                        "Gain": list(gain_scores.values()),
                    }
                )
                imp_df = imp_df.sort_values("Gain", ascending=False).head(20)
                fig = px.bar(
                    imp_df[::-1],
                    x="Gain",
                    y="Feature",
                    orientation="h",
                    title="Top 20 Features by Gain",
                    height=500,
                )
                st.plotly_chart(fig, width="stretch")
            else:
                st.info(
                    "Feature importance not available. "
                    "Run NB07 to generate the optimized model."
                )

# --- Footer ---
st.markdown("---")
st.caption(
    "Built with Streamlit & Plotly | Data: Kaggle Store Sales - Time Series Forecasting"
)
