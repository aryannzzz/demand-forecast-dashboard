import numpy as np
import pandas as pd

def main() -> None:
    np.random.seed(42)

    start_date = pd.Timestamp("2021-01-01")
    end_date = pd.Timestamp("2022-12-31")
    dates = pd.date_range(start_date, end_date, freq="D")
    n_days = len(dates)

    stores = list(range(1, 21))
    store_types = np.random.choice(list("abcd"), size=len(stores))
    assortments = np.random.choice(list("abc"), size=len(stores))
    unit_costs = np.random.uniform(1.5, 25.0, size=len(stores))
    ordering_costs = np.random.uniform(50.0, 200.0, size=len(stores))
    base_demands = np.random.randint(80, 401, size=len(stores))

    weekly_cycle = np.array([0.6, 1.0, 1.0, 1.0, 1.1, 1.4, 0.3])

    rows = []
    for idx, store in enumerate(stores):
        store_type = store_types[idx]
        assortment = assortments[idx]
        unit_cost = float(unit_costs[idx])
        ordering_cost = float(ordering_costs[idx])
        base_demand = base_demands[idx]

        promo_flags = np.random.binomial(1, 0.25, size=n_days)

        holidays_per_year = 12
        holiday_dates = []
        for year in [2021, 2022]:
            year_days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
            holiday_dates.extend(np.random.choice(year_days, holidays_per_year, replace=False))
        holiday_dates = set(pd.to_datetime(holiday_dates))
        holiday_labels = np.random.choice(list("abc"), size=len(holiday_dates), replace=True)
        holiday_map = dict(zip(holiday_dates, holiday_labels))

        school_holiday_days = []
        for year in [2021, 2022]:
            year_days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
            school_holiday_days.extend(np.random.choice(year_days, 60, replace=False))
        school_holiday_days = set(pd.to_datetime(school_holiday_days))

        trend = np.linspace(1.0, 1.0 + np.random.uniform(0.0, 0.15), n_days)
        yearly_cycle = 1.0 + 0.25 * np.sin(2 * np.pi * np.arange(n_days) / 365.0)

        for day_idx, date in enumerate(dates):
            is_sunday = date.weekday() == 6
            open_flag = 1
            if is_sunday and np.random.rand() < 0.15:
                open_flag = 0

            promo = int(promo_flags[day_idx])
            state_holiday = holiday_map.get(date, "0")
            school_holiday = 1 if date in school_holiday_days else 0

            promo_lift = 1.25 if promo == 1 else 1.0
            holiday_dip = 0.0 if open_flag == 0 else (0.5 if state_holiday != "0" else 1.0)
            noise = np.random.normal(0.0, 0.08)

            demand = (
                base_demand
                * trend[day_idx]
                * weekly_cycle[date.weekday()]
                * yearly_cycle[day_idx]
                * promo_lift
                * holiday_dip
                * (1.0 + noise)
            )
            sales = int(max(0, demand))
            customers = int(max(0, sales / 5 + np.random.normal(0, 3)))

            current_inventory = np.random.randint(sales * 2 if sales > 0 else 0, sales * 6 + 1)

            rows.append(
                {
                    "Store": store,
                    "Date": date.date(),
                    "Sales": sales,
                    "Customers": customers,
                    "Open": open_flag,
                    "Promo": promo,
                    "StateHoliday": state_holiday,
                    "SchoolHoliday": school_holiday,
                    "StoreType": store_type,
                    "Assortment": assortment,
                    "CurrentInventory": current_inventory,
                    "UnitCost": unit_cost,
                    "OrderingCost": ordering_cost,
                }
            )

    df = pd.DataFrame(rows)
    output_path = "data/rossmann_data.csv"
    df.to_csv(output_path, index=False)
    print(f"Data generated: {len(df)} rows")


if __name__ == "__main__":
    main()
