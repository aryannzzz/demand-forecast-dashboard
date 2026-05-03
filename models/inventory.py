from math import sqrt

import numpy as np
import pandas as pd
from scipy.stats import norm


def calculate_safety_stock(
    avg_daily_demand: float,
    std_daily_demand: float,
    avg_lead_time_days: float,
    std_lead_time_days: float,
    service_level: float,
) -> float:
    z_score = norm.ppf(service_level)
    return z_score * sqrt(
        avg_lead_time_days * (std_daily_demand**2)
        + (avg_daily_demand**2) * (std_lead_time_days**2)
    )


def calculate_reorder_point(
    avg_daily_demand: float,
    avg_lead_time_days: float,
    safety_stock: float,
) -> float:
    return avg_daily_demand * avg_lead_time_days + safety_stock


def calculate_eoq(
    annual_demand: float,
    ordering_cost_per_order: float,
    holding_cost_per_unit_per_year: float,
) -> float:
    if holding_cost_per_unit_per_year == 0:
        return 0.0
    return sqrt(2 * annual_demand * ordering_cost_per_order / holding_cost_per_unit_per_year)


def calculate_days_of_supply(current_inventory: float, avg_daily_demand: float) -> float:
    if avg_daily_demand == 0:
        return float("inf")
    return current_inventory / avg_daily_demand


def classify_alert(current_inventory: float, reorder_point: float, safety_stock: float) -> str:
    if current_inventory <= safety_stock:
        return "CRITICAL"
    if current_inventory <= reorder_point:
        return "WARNING"
    return "OK"


def compute_inventory_table(
    df: pd.DataFrame,
    lead_time_days: float,
    std_lead_time_days: float,
    service_level: float,
    ordering_cost_override=None,
    holding_cost_pct: float = 0.25,
) -> pd.DataFrame:
    df = df.sort_values(["Store", "Date"]).copy()

    rows = []
    for store_id, store_df in df.groupby("Store"):
        recent = store_df.tail(90)
        avg_daily_demand = float(recent["Sales"].mean())
        std_daily_demand = float(recent["Sales"].std(ddof=0))
        annual_demand = avg_daily_demand * 365

        unit_cost = float(store_df["UnitCost"].iloc[-1])
        holding_cost = unit_cost * holding_cost_pct

        ordering_cost = float(store_df["OrderingCost"].iloc[-1])
        if ordering_cost_override is not None:
            ordering_cost = float(ordering_cost_override)

        safety_stock = calculate_safety_stock(
            avg_daily_demand,
            std_daily_demand,
            lead_time_days,
            std_lead_time_days,
            service_level,
        )
        reorder_point = calculate_reorder_point(avg_daily_demand, lead_time_days, safety_stock)
        eoq = calculate_eoq(annual_demand, ordering_cost, holding_cost)
        current_inventory = float(store_df["CurrentInventory"].iloc[-1])
        days_of_supply = calculate_days_of_supply(current_inventory, avg_daily_demand)
        alert = classify_alert(current_inventory, reorder_point, safety_stock)

        rows.append(
            {
                "Store": int(store_id),
                "Alert": alert,
                "CurrentInventory": current_inventory,
                "ROP": reorder_point,
                "SafetyStock": safety_stock,
                "EOQ": eoq,
                "DaysOfSupply": days_of_supply,
                "AvgDailyDemand": avg_daily_demand,
                "UnitCost": unit_cost,
            }
        )

    return pd.DataFrame(rows)
