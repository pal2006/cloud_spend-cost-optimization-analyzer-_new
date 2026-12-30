"""Simple run-rate projection for the latest observed calendar month."""

from __future__ import annotations

import calendar
import math

import pandas as pd


def project_monthly_spend(frame: pd.DataFrame, monthly_budget: float) -> dict[str, float | int | str]:
    """Compare the latest visible calendar month's filtered spend with one budget.

    If the selected data spans multiple months, earlier months are not included
    in the actual-spend/budget comparison. The projection scales that month's
    observed filtered daily average across its full calendar month.
    """
    if not math.isfinite(monthly_budget) or monthly_budget <= 0:
        raise ValueError("monthly_budget must be a finite value greater than zero.")
    if frame.empty:
        return {
            "month": "No data",
            "actual_spend": 0.0,
            "remaining_budget": monthly_budget,
            "budget_utilization_pct": 0.0,
            "projected_spend": 0.0,
            "budget_exceeded": False,
            "observed_days": 0,
            "days_in_month": 0,
        }

    dated = frame.assign(_Date=pd.to_datetime(frame["Date"], errors="coerce")).dropna(
        subset=["_Date"]
    )
    if dated.empty:
        return project_monthly_spend(frame.iloc[0:0], monthly_budget)

    latest = dated["_Date"].max()
    month_rows = dated[
        (dated["_Date"].dt.year == latest.year)
        & (dated["_Date"].dt.month == latest.month)
    ]
    actual = float(month_rows["Cost_USD"].sum())
    first_observed_date = month_rows["_Date"].min().normalize()
    last_observed_date = month_rows["_Date"].max().normalize()
    observed_days = int((last_observed_date - first_observed_date).days) + 1
    days_in_month = calendar.monthrange(latest.year, latest.month)[1]
    projected = actual / observed_days * days_in_month if observed_days else 0.0
    return {
        "month": latest.strftime("%B %Y"),
        "actual_spend": actual,
        "remaining_budget": monthly_budget - actual,
        "budget_utilization_pct": actual / monthly_budget * 100,
        "projected_spend": projected,
        "budget_exceeded": actual > monthly_budget,
        "observed_days": observed_days,
        "days_in_month": days_in_month,
    }
