"""Cost aggregation helpers independent of the dashboard."""

from __future__ import annotations

import pandas as pd


def total_cost(frame: pd.DataFrame) -> float:
    return float(frame["Cost_USD"].sum())


def daily_cost(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.assign(Date=pd.to_datetime(frame["Date"])).groupby("Date", as_index=False)[
        "Cost_USD"
    ].sum()
    return result.sort_values("Date").reset_index(drop=True)


def monthly_cost(frame: pd.DataFrame) -> pd.DataFrame:
    dated = frame.assign(Month=pd.to_datetime(frame["Date"]).dt.to_period("M").astype(str))
    result = dated.groupby("Month", as_index=False)["Cost_USD"].sum()
    return result.sort_values("Month").reset_index(drop=True)


def service_cost(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.groupby("Service", as_index=False)["Cost_USD"].sum()
    return result.sort_values("Cost_USD", ascending=False).reset_index(drop=True)


def average_daily_cost(frame: pd.DataFrame) -> float:
    if frame.empty:
        return 0.0
    dates = pd.to_datetime(frame["Date"]).dt.normalize().nunique()
    return total_cost(frame) / dates if dates else 0.0


def cost_trend(frame: pd.DataFrame) -> pd.DataFrame:
    """Return daily expenditure and its seven-day rolling average."""
    result = daily_cost(frame)
    result["Rolling_7_Day_USD"] = result["Cost_USD"].rolling(7, min_periods=1).mean()
    return result
