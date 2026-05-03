# Demand Forecasting & Inventory Optimization Dashboard

This portfolio project showcases an FMCG supply chain scenario inspired by P&G-style planning. It combines demand forecasting with inventory optimization to demonstrate how daily sales signals can translate into replenishment policies, risk alerts, and actionable decisions across a multi-store retail network.

## How to run

```bash
pip install -r requirements.txt
python data/generate_data.py
streamlit run app.py
```

## What it does

- **Overview:** Fleet-wide KPIs, top revenue stores, and inventory alerts.
- **Demand Forecast:** Store-level forecasts with confidence bands and seasonality (Prophet).
- **Inventory Optimizer:** Safety stock, ROP, EOQ, DOS, and a replenishment simulation.
- **Model Performance:** Test-set accuracy, residuals, and feature importance/changepoints.

## Methodology

- **Prophet:** Multiplicative seasonality with promo and holiday regressors.
- **XGBoost:** Feature-engineered lags and rolling means for non-linear demand drivers.
- **Inventory math:** Safety stock, reorder point, EOQ, and days of supply computed from recent demand and cost inputs.

## Extending to real data

The synthetic dataset mirrors the Rossmann schema; you can swap in the Kaggle Rossmann data by mapping column names and updating the CSV path in the app.

## Tech stack

![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B?logo=streamlit&logoColor=white)
![Prophet](https://img.shields.io/badge/Prophet-1.1.5+-1F77B4)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-F7931E)
![Plotly](https://img.shields.io/badge/Plotly-5.18+-3F4F75?logo=plotly&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
