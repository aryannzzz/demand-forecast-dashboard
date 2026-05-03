import os
from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from models.forecaster import ProphetForecaster, XGBForecaster, load_model, save_model
from models.inventory import compute_inventory_table
from utils.metrics import mae, mape, rmse
from utils.preprocessing import load_and_prepare, train_test_split_by_date

st.set_page_config(
    page_title="Demand Forecast & Inventory",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLORS = {
    "primary": "#2A9D8F",
    "dark": "#264653",
    "accent": "#E76F51",
    "muted": "#9BA4B5",
    "warning": "#E9C46A",
    "critical": "#E63946",
    "ok": "#57CC99",
}


def apply_plotly_layout(fig: go.Figure, height: int = 400) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_family="sans-serif",
        font_color="#333333",
        margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=height,
    )
    return fig


@st.cache_data
def load_prepared_data(csv_path: str, mtime: float) -> pd.DataFrame:
    _ = mtime
    return load_and_prepare(csv_path)


@st.cache_data
def get_inventory_table(
    df: pd.DataFrame,
    lead_time: int,
    lead_time_std: int,
    service_level: float,
    holding_cost_pct: float,
) -> pd.DataFrame:
    return compute_inventory_table(
        df,
        lead_time,
        lead_time_std,
        service_level,
        holding_cost_pct=holding_cost_pct,
    )


@st.cache_resource
def get_fitted_model(store_id: int, model_choice: str, train_df: pd.DataFrame):
    if model_choice == "Prophet":
        cache_path = f"models/saved/prophet_store{store_id}.pkl"
        if os.path.exists(cache_path):
            return load_model(cache_path)
        model = ProphetForecaster()
        model.fit(train_df)
        save_model(model, cache_path)
        return model

    cache_path = f"models/saved/xgb_store{store_id}.pkl"
    if os.path.exists(cache_path):
        return load_model(cache_path)
    model = XGBForecaster()
    model.fit(train_df)
    save_model(model, cache_path)
    return model


def build_future_features(store_df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    last_row = store_df.iloc[-1]
    last_date = last_row["Date"]

    future_dates = pd.date_range(last_date + timedelta(days=1), periods=horizon, freq="D")
    future_df = pd.DataFrame({"Date": future_dates})
    future_df["DayOfWeek"] = future_df["Date"].dt.dayofweek + 1
    future_df["Month"] = future_df["Date"].dt.month
    future_df["Year"] = future_df["Date"].dt.year
    future_df["WeekOfYear"] = future_df["Date"].dt.isocalendar().week.astype(int)
    future_df["IsWeekend"] = future_df["DayOfWeek"].isin([6, 7]).astype(int)
    future_df["IsMonthEnd"] = future_df["Date"].dt.is_month_end.astype(int)

    for col in [
        "SalesLag7",
        "SalesLag14",
        "SalesLag28",
        "SalesRolling7",
        "SalesRolling14",
        "SalesRolling28",
        "PromoRunning",
        "HolidayFlag",
    ]:
        future_df[col] = last_row[col]

    return future_df


csv_path = "data/rossmann_data.csv"
mtime = os.path.getmtime(csv_path) if os.path.exists(csv_path) else 0
raw_df = load_prepared_data(csv_path, mtime)

store_type_map = raw_df.groupby("Store")["StoreType"].first().to_dict()

st.sidebar.header("📦 P&G Supply Chain Demo")
store_id = st.sidebar.selectbox(
    "Select Store / SKU",
    options=sorted(raw_df["Store"].unique()),
    format_func=lambda x: f"Store {x} ({store_type_map.get(x, 'a')})",
)

st.sidebar.markdown("---")
model_choice = st.sidebar.radio("Forecast model", ["Prophet", "XGBoost"])
horizon = st.sidebar.slider("Forecast horizon (days)", 30, 90, 60, step=15)

st.sidebar.markdown("---")
lead_time = st.sidebar.slider("Lead time (days)", 3, 30, 7)
lead_time_std = st.sidebar.slider("Lead time variability (days std)", 0, 10, 2)
service_level = st.sidebar.slider("Service level (%)", 85, 99, 95) / 100
holding_cost_pct = (
    st.sidebar.slider("Annual holding cost (% of unit cost)", 10, 40, 25) / 100
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Dataset: synthetic FMCG (Rossmann schema) · Models: Prophet + XGBoost"
)

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Overview", "📈 Demand Forecast", "🏭 Inventory Optimizer", "🔬 Model Performance"]
)

with tab1:
    st.subheader("Fleet Snapshot")
    max_date = raw_df["Date"].max()
    last_30 = raw_df[raw_df["Date"] > max_date - pd.Timedelta(days=30)]
    prior_30 = raw_df[
        (raw_df["Date"] <= max_date - pd.Timedelta(days=30))
        & (raw_df["Date"] > max_date - pd.Timedelta(days=60))
    ]

    total_sales = int(last_30["Sales"].sum())
    prior_sales = int(prior_30["Sales"].sum())
    sales_delta = total_sales - prior_sales

    avg_daily = last_30.groupby("Store")["Sales"].mean().mean()
    prior_avg_daily = prior_30.groupby("Store")["Sales"].mean().mean()
    avg_delta = avg_daily - prior_avg_daily

    inventory_table = get_inventory_table(
        raw_df, lead_time, lead_time_std, service_level, holding_cost_pct
    )
    risk_count = int(inventory_table["Alert"].isin(["CRITICAL", "WARNING"]).sum())

    metrics_cache = st.session_state.get("metrics", {})
    mape_values = []
    for store_metrics in metrics_cache.values():
        for model_metrics in store_metrics.values():
            mape_values.append(model_metrics["mape"])
    avg_mape = np.mean(mape_values) if mape_values else None

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Sales (30d)", f"{total_sales:,}", delta=f"{sales_delta:,}")
    col2.metric(
        "Avg Daily Demand / Store",
        f"{avg_daily:.1f}",
        delta=f"{avg_delta:.1f}",
    )
    col3.metric(
        "Stores at Risk",
        f"{risk_count}",
        delta_color="inverse",
    )
    col4.metric(
        "Avg Forecast Accuracy",
        f"{avg_mape:.2f}%" if avg_mape is not None else "Train model first",
    )

    st.divider()

    left, right = st.columns([0.6, 0.4])
    with left:
        fleet_daily = raw_df.groupby("Date", as_index=False)["Sales"].sum()
        fleet_daily["Rolling7"] = fleet_daily["Sales"].rolling(7).mean()

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=fleet_daily["Date"],
                y=fleet_daily["Sales"],
                name="Daily Sales",
                marker_color=COLORS["muted"],
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fleet_daily["Date"],
                y=fleet_daily["Rolling7"],
                mode="lines",
                name="7D Avg",
                line=dict(color=COLORS["accent"], width=3),
            )
        )
        fig.update_layout(title="Fleet Sales Trend", xaxis_showgrid=False, yaxis_showgrid=False)
        apply_plotly_layout(fig)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        revenue_30 = (
            last_30.assign(Revenue=last_30["Sales"] * last_30["UnitCost"])
            .groupby(["Store", "StoreType"], as_index=False)["Revenue"]
            .sum()
            .sort_values("Revenue", ascending=False)
            .head(5)
        )
        revenue_30["Label"] = revenue_30.apply(
            lambda x: f"Store {int(x['Store'])} ({x['StoreType']})", axis=1
        )

        fig = go.Figure(
            go.Bar(
                x=revenue_30["Revenue"],
                y=revenue_30["Label"],
                orientation="h",
                marker=dict(
                    color=revenue_30["Revenue"],
                    colorscale=[COLORS["dark"], COLORS["primary"]],
                ),
            )
        )
        fig.update_layout(title="Top 5 Stores by 30-Day Revenue", xaxis_showgrid=False)
        apply_plotly_layout(fig)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    alert_icons = {"CRITICAL": "🔴", "WARNING": "🟡", "OK": "🟢"}
    display_df = inventory_table.copy()
    display_df["Alert"] = display_df["Alert"].map(
        lambda x: f"{alert_icons.get(x, '')} {x}"
    )
    display_df["DaysOfSupply"] = display_df["DaysOfSupply"].apply(
        lambda x: "∞" if np.isinf(x) else f"{x:.2f}"
    )

    display_df = display_df[
        [
            "Store",
            "Alert",
            "CurrentInventory",
            "ROP",
            "SafetyStock",
            "EOQ",
            "DaysOfSupply",
            "AvgDailyDemand",
            "UnitCost",
        ]
    ]

    st.dataframe(
        display_df,
        column_config={
            "CurrentInventory": st.column_config.NumberColumn(format="%.2f"),
            "ROP": st.column_config.NumberColumn(format="%.2f"),
            "SafetyStock": st.column_config.NumberColumn(format="%.2f"),
            "EOQ": st.column_config.NumberColumn(format="%.2f"),
            "AvgDailyDemand": st.column_config.NumberColumn(format="%.2f"),
            "UnitCost": st.column_config.NumberColumn(format="%.2f"),
        },
        use_container_width=True,
        hide_index=True,
    )
    st.caption("Inventory parameters from sidebar · Refresh to recalculate")

with tab2:
    store_df = raw_df[raw_df["Store"] == store_id].copy()
    train_df, test_df = train_test_split_by_date(raw_df, store_id, test_months=3)

    with st.spinner(f"Training {model_choice} on Store {store_id}..."):
        model = get_fitted_model(store_id, model_choice, train_df)

    if "metrics" not in st.session_state:
        st.session_state["metrics"] = {}
    if "predictions" not in st.session_state:
        st.session_state["predictions"] = {}

    if model_choice == "Prophet":
        forecast = model.predict(periods=horizon)
        forecast_start = train_df["Date"].max()
        history = store_df.tail(180)

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=history["Date"],
                y=history["Sales"],
                mode="lines",
                name="Historical Sales",
                line=dict(color="#999999"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=forecast["ds"],
                y=forecast["yhat"],
                mode="lines",
                name="Forecast",
                line=dict(color=COLORS["primary"], width=3),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=forecast["ds"],
                y=forecast["yhat_upper"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=forecast["ds"],
                y=forecast["yhat_lower"],
                mode="lines",
                fill="tonexty",
                fillcolor="rgba(42,157,143,0.15)",
                line=dict(width=0),
                name="Confidence interval",
            )
        )
        fig.add_shape(
            type="line",
            x0=forecast_start,
            x1=forecast_start,
            y0=0,
            y1=1,
            xref="x",
            yref="paper",
            line=dict(color=COLORS["accent"], dash="dash"),
        )
        fig.add_annotation(
            x=forecast_start,
            y=1,
            xref="x",
            yref="paper",
            text="Forecast start",
            showarrow=False,
            yshift=10,
        )
        fig.update_layout(xaxis_showgrid=False, yaxis_showgrid=True, yaxis_gridcolor="#E5E5E5")
        apply_plotly_layout(fig)

        st.plotly_chart(fig, use_container_width=True)

        forecast_horizon = forecast[forecast["ds"] > forecast_start].head(horizon)
        peak_row = forecast_horizon.loc[forecast_horizon["yhat"].idxmax()]
        trough_row = forecast_horizon.loc[forecast_horizon["yhat"].idxmin()]
        avg_forecast = forecast_horizon["yhat"].mean()
        total_forecast = forecast_horizon["yhat"].sum()

        summary = (
            f"Peak forecast day: {peak_row['ds'].date()} ({peak_row['yhat']:.0f} units)\n"
            f"Trough forecast day: {trough_row['ds'].date()} ({trough_row['yhat']:.0f} units)\n"
            f"Avg forecast demand: {avg_forecast:.1f} units/day\n"
            f"Total forecast ({horizon}d): {total_forecast:,.0f} units\n"
            "Promo days in horizon: N/A"
        )
        st.info(summary)

        st.divider()
        st.subheader("Seasonality Decomposition")
        comp = forecast.copy()
        comp["DayOfWeek"] = comp["ds"].dt.dayofweek
        comp["Month"] = comp["ds"].dt.month

        weekly = comp.groupby("DayOfWeek")["weekly"].mean().reset_index()
        yearly = comp.groupby("Month")["yearly"].mean().reset_index()

        c1, c2, c3 = st.columns(3)
        with c1:
            fig = go.Figure(
                go.Scatter(
                    x=comp["ds"],
                    y=comp["trend"],
                    mode="lines",
                    line=dict(color=COLORS["primary"]),
                )
            )
            fig.update_layout(title="Trend", xaxis_showgrid=False, yaxis_showgrid=True)
            apply_plotly_layout(fig, height=200)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig = go.Figure(
                go.Scatter(
                    x=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                    y=weekly["weekly"],
                    mode="lines+markers",
                    line=dict(color=COLORS["accent"]),
                )
            )
            fig.update_layout(title="Weekly Seasonality", xaxis_showgrid=False, yaxis_showgrid=True)
            apply_plotly_layout(fig, height=200)
            st.plotly_chart(fig, use_container_width=True)

        with c3:
            fig = go.Figure(
                go.Scatter(
                    x=[
                        "Jan",
                        "Feb",
                        "Mar",
                        "Apr",
                        "May",
                        "Jun",
                        "Jul",
                        "Aug",
                        "Sep",
                        "Oct",
                        "Nov",
                        "Dec",
                    ],
                    y=yearly["yearly"],
                    mode="lines+markers",
                    line=dict(color=COLORS["dark"]),
                )
            )
            fig.update_layout(title="Yearly Seasonality", xaxis_showgrid=False, yaxis_showgrid=True)
            apply_plotly_layout(fig, height=200)
            st.plotly_chart(fig, use_container_width=True)

        pred_test = model.predict(periods=len(test_df), future_df=test_df)
        test_pred = pred_test["yhat"].values

    else:
        future_df = build_future_features(store_df, horizon)
        predictions = model.predict(future_df)
        forecast_start = train_df["Date"].max()

        history = store_df.tail(180)
        forecast_dates = future_df["Date"]

        train_preds = model.predict(train_df)
        residual_std = float(np.std(train_df["Sales"].values - train_preds))

        upper = predictions + 1.96 * residual_std
        lower = predictions - 1.96 * residual_std

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=history["Date"],
                y=history["Sales"],
                mode="lines",
                name="Historical Sales",
                line=dict(color="#999999"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=forecast_dates,
                y=predictions,
                mode="lines",
                name="Forecast",
                line=dict(color=COLORS["primary"], width=3),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=forecast_dates,
                y=upper,
                mode="lines",
                line=dict(width=0),
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=forecast_dates,
                y=lower,
                mode="lines",
                fill="tonexty",
                fillcolor="rgba(42,157,143,0.15)",
                line=dict(width=0),
                name="Confidence interval",
            )
        )
        fig.add_shape(
            type="line",
            x0=forecast_start,
            x1=forecast_start,
            y0=0,
            y1=1,
            xref="x",
            yref="paper",
            line=dict(color=COLORS["accent"], dash="dash"),
        )
        fig.add_annotation(
            x=forecast_start,
            y=1,
            xref="x",
            yref="paper",
            text="Forecast start",
            showarrow=False,
            yshift=10,
        )
        fig.update_layout(xaxis_showgrid=False, yaxis_showgrid=True, yaxis_gridcolor="#E5E5E5")
        apply_plotly_layout(fig)
        st.plotly_chart(fig, use_container_width=True)

        peak_idx = int(np.argmax(predictions))
        trough_idx = int(np.argmin(predictions))
        avg_forecast = float(np.mean(predictions))
        total_forecast = float(np.sum(predictions))

        summary = (
            f"Peak forecast day: {forecast_dates.iloc[peak_idx].date()} ({predictions[peak_idx]:.0f} units)\n"
            f"Trough forecast day: {forecast_dates.iloc[trough_idx].date()} ({predictions[trough_idx]:.0f} units)\n"
            f"Avg forecast demand: {avg_forecast:.1f} units/day\n"
            f"Total forecast ({horizon}d): {total_forecast:,.0f} units\n"
            "Promo days in horizon: N/A"
        )
        st.info(summary)

        st.divider()
        st.info("Seasonality decomposition is available for Prophet models only.")

        test_pred = model.predict(test_df)

    if not test_df.empty:
        naive = test_df["Sales"].shift(1).bfill()
        current_metrics = {
            "mape": float(mape(test_df["Sales"], test_pred)),
            "rmse": float(rmse(test_df["Sales"], test_pred)),
            "mae": float(mae(test_df["Sales"], test_pred)),
            "naive_mape": float(mape(test_df["Sales"], naive)),
            "naive_rmse": float(rmse(test_df["Sales"], naive)),
            "naive_mae": float(mae(test_df["Sales"], naive)),
        }
        st.session_state["metrics"].setdefault(store_id, {})[model_choice] = current_metrics
        st.session_state["predictions"].setdefault(store_id, {})[model_choice] = {
            "dates": test_df["Date"],
            "actual": test_df["Sales"].values,
            "predicted": test_pred,
        }

with tab3:
    st.subheader("Inventory Policy Explained")
    with st.expander("How are these calculated? ▾"):
        st.latex(
            r"Safety\ Stock = Z \cdot \sqrt{\bar{L} \cdot \sigma_d^2 + \bar{d}^2 \cdot \sigma_L^2}"
        )
        st.latex(r"ROP = \bar{d} \cdot \bar{L} + SS")
        st.latex(r"EOQ = \sqrt{\frac{2 \cdot D \cdot S}{H}}")
        st.latex(r"DOS = \frac{I_{current}}{\bar{d}}")
        st.write(
            "Safety stock buffers against uncertainty in demand and lead times. ROP is the"
            " inventory level that triggers a replenishment order based on average demand."
        )
        st.write(
            "EOQ balances ordering and holding costs to minimize total cost. DOS shows how"
            " long current stock will last at the current demand rate."
        )

    store_inventory = inventory_table[inventory_table["Store"] == store_id].iloc[0]

    g1, g2 = st.columns(2)
    with g1:
        max_val = max(store_inventory["CurrentInventory"], store_inventory["ROP"]) * 1.5
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=store_inventory["CurrentInventory"],
                title={"text": "Current Inventory vs ROP"},
                gauge={
                    "axis": {"range": [0, max_val]},
                    "steps": [
                        {"range": [0, store_inventory["SafetyStock"]], "color": COLORS["critical"]},
                        {
                            "range": [
                                store_inventory["SafetyStock"],
                                store_inventory["ROP"],
                            ],
                            "color": COLORS["warning"],
                        },
                        {"range": [store_inventory["ROP"], max_val], "color": COLORS["ok"]},
                    ],
                    "threshold": {
                        "line": {"color": COLORS["accent"], "width": 4},
                        "value": store_inventory["ROP"],
                    },
                },
            )
        )
        apply_plotly_layout(fig, height=300)
        st.plotly_chart(fig, use_container_width=True)

    with g2:
        dos_val = store_inventory["DaysOfSupply"]
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=min(dos_val, 30),
                title={"text": "Days of Supply"},
                gauge={
                    "axis": {"range": [0, 30]},
                    "steps": [
                        {"range": [0, 7], "color": COLORS["critical"]},
                        {"range": [7, 14], "color": COLORS["warning"]},
                        {"range": [14, 30], "color": COLORS["ok"]},
                    ],
                },
            )
        )
        apply_plotly_layout(fig, height=300)
        st.plotly_chart(fig, use_container_width=True)

    g3, g4 = st.columns(2)
    with g3:
        safety_pct = (
            store_inventory["CurrentInventory"] / store_inventory["SafetyStock"] * 100
            if store_inventory["SafetyStock"] > 0
            else 0
        )
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=min(safety_pct, 300),
                title={"text": "Safety Stock Coverage"},
                gauge={
                    "axis": {"range": [0, 300]},
                    "steps": [
                        {"range": [0, 100], "color": COLORS["critical"]},
                        {"range": [100, 150], "color": COLORS["warning"]},
                        {"range": [150, 300], "color": COLORS["ok"]},
                    ],
                },
            )
        )
        apply_plotly_layout(fig, height=300)
        st.plotly_chart(fig, use_container_width=True)

    with g4:
        avg_daily = store_inventory["AvgDailyDemand"]
        eoq = store_inventory["EOQ"]
        days_between = eoq / avg_daily if avg_daily > 0 else 0
        st.metric("EOQ vs Avg Order Size", f"{eoq:.0f} units")
        st.caption(f"Suggested order qty: {eoq:.0f} units every ~{days_between:.0f} days")

    st.divider()
    st.subheader("Replenishment Simulation")
    sim_days = 90
    inventory_levels = []
    replenishment_days = []
    current_inv = store_inventory["CurrentInventory"]
    avg_daily = store_inventory["AvgDailyDemand"]

    for day in range(sim_days):
        demand = avg_daily * (1 + np.random.normal(0, 0.05))
        current_inv = max(0, current_inv - demand)
        if current_inv <= store_inventory["ROP"]:
            current_inv += store_inventory["EOQ"]
            replenishment_days.append(day)
        inventory_levels.append(current_inv)

    sim_dates = pd.date_range(raw_df["Date"].max() + timedelta(days=1), periods=sim_days, freq="D")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sim_dates,
            y=inventory_levels,
            fill="tozeroy",
            mode="lines",
            line=dict(color=COLORS["primary"]),
            fillcolor="rgba(42,157,143,0.3)",
            name="Inventory",
        )
    )
    fig.add_hline(
        y=store_inventory["ROP"],
        line_dash="dash",
        line_color=COLORS["accent"],
        annotation_text="ROP",
    )
    fig.add_hline(
        y=store_inventory["SafetyStock"],
        line_dash="dash",
        line_color=COLORS["critical"],
        annotation_text="Safety Stock",
    )

    for day in replenishment_days:
        fig.add_shape(
            type="line",
            x0=sim_dates[day],
            x1=sim_dates[day],
            y0=0,
            y1=1,
            xref="x",
            yref="paper",
            line=dict(color=COLORS["ok"], dash="dot"),
        )

    fig.update_layout(title="Simulated 90-Day Inventory Level", xaxis_showgrid=False)
    apply_plotly_layout(fig)
    st.plotly_chart(fig, use_container_width=True)

with tab4:
    if "metrics" not in st.session_state or store_id not in st.session_state["metrics"]:
        st.info("Go to Demand Forecast tab and select a store to train a model.")
    else:
        model_metrics = st.session_state["metrics"].get(store_id, {}).get(model_choice)
        preds = st.session_state["predictions"].get(store_id, {}).get(model_choice)
        if not model_metrics or not preds:
            st.info("Go to Demand Forecast tab and select a store to train a model.")
        else:
            col1, col2, col3 = st.columns(3)
            col1.metric(
                "MAPE (%)",
                f"{model_metrics['mape']:.2f}",
                delta=f"vs naive {model_metrics['naive_mape']:.2f}",
            )
            col2.metric(
                "RMSE (units)",
                f"{model_metrics['rmse']:.2f}",
                delta=f"vs naive {model_metrics['naive_rmse']:.2f}",
            )
            col3.metric(
                "MAE (units)",
                f"{model_metrics['mae']:.2f}",
                delta=f"vs naive {model_metrics['naive_mae']:.2f}",
            )

            st.divider()
            left, right = st.columns(2)
            with left:
                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=preds["dates"],
                        y=preds["actual"],
                        mode="lines",
                        name="Actual",
                        line=dict(color="#999999"),
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=preds["dates"],
                        y=preds["predicted"],
                        mode="lines",
                        name="Predicted",
                        line=dict(color=COLORS["accent"], dash="dash"),
                    )
                )
                fig.update_layout(title="Actual vs Predicted (test set)", xaxis_showgrid=False)
                apply_plotly_layout(fig)
                st.plotly_chart(fig, use_container_width=True)

            with right:
                residuals = preds["actual"] - preds["predicted"]
                colors = [COLORS["critical"] if r < 0 else COLORS["ok"] for r in residuals]
                fig = go.Figure(
                    go.Scatter(
                        x=preds["predicted"],
                        y=residuals,
                        mode="markers",
                        marker=dict(color=colors),
                    )
                )
                fig.add_hline(y=0, line_dash="dash", line_color=COLORS["dark"])
                fig.update_layout(title="Residuals (actual - predicted)", xaxis_showgrid=False)
                apply_plotly_layout(fig)
                st.plotly_chart(fig, use_container_width=True)

            st.divider()
            if model_choice == "XGBoost":
                xgb_model = model.model
                importances = xgb_model.feature_importances_
                features = XGBForecaster.FEATURE_COLS
                fi_df = pd.DataFrame({"Feature": features, "Importance": importances})
                fi_df = fi_df.sort_values("Importance", ascending=False).head(12)
                fig = go.Figure(
                    go.Bar(
                        x=fi_df["Importance"],
                        y=fi_df["Feature"],
                        orientation="h",
                        marker_color=COLORS["dark"],
                    )
                )
                fig.update_layout(title="Feature Importance", xaxis_showgrid=False)
                apply_plotly_layout(fig)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.dataframe(
                    pd.DataFrame({"Changepoints": model.model.changepoints}).sort_values(
                        "Changepoints"
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
