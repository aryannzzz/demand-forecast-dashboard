import logging
import os
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

try:
    from prophet import Prophet
except Exception as exc:  # pragma: no cover - import guard for optional dependency
    Prophet = None
    _PROPHET_IMPORT_ERROR = exc


class ProphetForecaster:
    def __init__(self):
        if Prophet is None:
            raise ImportError(
                "Prophet failed to import. Install cmdstanpy and prophet, then retry."
            ) from _PROPHET_IMPORT_ERROR

        logging.getLogger("prophet").setLevel(logging.ERROR)
        self.model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            seasonality_mode="multiplicative",
            changepoint_prior_scale=0.05,
        )
        self.model.add_regressor("Promo", standardize=False)
        self.model.add_regressor("HolidayFlag", standardize=False)

    def fit(self, train_df: pd.DataFrame) -> None:
        df = train_df.copy()
        if "Open" in df.columns:
            df = df[df["Open"] == 1]

        df = df.rename(columns={"Date": "ds", "Sales": "y"})
        df = df[["ds", "y", "Promo", "HolidayFlag"]]
        self.model.fit(df)

    def predict(self, periods: int, future_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        if future_df is None:
            future = self.model.make_future_dataframe(periods=periods)
            future["Promo"] = 0
            future["HolidayFlag"] = 0
        else:
            future = future_df.copy()
            future = future.rename(columns={"Date": "ds"})
            if "Promo" not in future.columns:
                future["Promo"] = 0
            if "HolidayFlag" not in future.columns:
                future["HolidayFlag"] = 0
            future = future[["ds", "Promo", "HolidayFlag"]]

        forecast = self.model.predict(future)
        return forecast[["ds", "yhat", "yhat_lower", "yhat_upper", "trend", "weekly", "yearly"]]

    def components(self) -> pd.DataFrame:
        return self.model.predict(self.model.history)[
            ["ds", "yhat", "yhat_lower", "yhat_upper", "trend", "weekly", "yearly"]
        ]


class XGBForecaster:
    FEATURE_COLS = [
        "DayOfWeek",
        "Month",
        "Year",
        "WeekOfYear",
        "IsWeekend",
        "IsMonthEnd",
        "SalesLag7",
        "SalesLag14",
        "SalesLag28",
        "SalesRolling7",
        "SalesRolling14",
        "SalesRolling28",
        "PromoRunning",
        "HolidayFlag",
    ]

    def __init__(self):
        self.model = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        )

    def fit(self, train_df: pd.DataFrame) -> None:
        df = train_df.copy()
        if "Open" in df.columns:
            df = df[df["Open"] == 1]

        x_train = df[self.FEATURE_COLS]
        y_train = df["Sales"]
        self.model.fit(x_train, y_train)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict(df[self.FEATURE_COLS])


def save_model(model, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str):
    return joblib.load(path)
