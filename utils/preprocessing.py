import pandas as pd

def load_and_prepare(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=["Date"])
    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)

    df.loc[df["Open"] == 0, "Sales"] = 0

    df["DayOfWeek"] = df["Date"].dt.dayofweek + 1
    df["Month"] = df["Date"].dt.month
    df["Year"] = df["Date"].dt.year
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
    df["IsWeekend"] = df["DayOfWeek"].isin([6, 7]).astype(int)
    df["IsMonthEnd"] = df["Date"].dt.is_month_end.astype(int)

    for lag in [7, 14, 28]:
        df[f"SalesLag{lag}"] = df.groupby("Store")["Sales"].shift(lag)

    for window in [7, 14, 28]:
        df[f"SalesRolling{window}"] = (
            df.groupby("Store")["Sales"].shift(1).rolling(window).mean().reset_index(level=0, drop=True)
        )

    df["PromoRunning"] = df["Promo"]
    df["HolidayFlag"] = (df["StateHoliday"] != "0").astype(int)

    df = (
        df.groupby("Store", group_keys=True)
        .apply(lambda x: x.dropna(), include_groups=False)
        .reset_index(level=0)
        .reset_index(drop=True)
    )
    return df


def train_test_split_by_date(df: pd.DataFrame, store_id: int, test_months: int = 3):
    store_df = df[df["Store"] == store_id].copy()
    if store_df.empty:
        return store_df, store_df

    last_date = store_df["Date"].max()
    cutoff = last_date - pd.DateOffset(months=test_months)

    train_df = store_df[store_df["Date"] <= cutoff]
    test_df = store_df[store_df["Date"] > cutoff]
    return train_df, test_df
