"""Transparent heuristic recommendations for potential cost optimization."""

from __future__ import annotations

import pandas as pd


LOW_CPU_THRESHOLD_PCT = 20.0
LOW_USAGE_HOURS_THRESHOLD = 2.0
LOW_CPU_SAVINGS_RATE = 0.20
LOW_USAGE_SAVINGS_RATE = 0.30


def _monthly_run_rate(cost: float, observed_days: int) -> float:
    return cost / observed_days * 30 if observed_days else 0.0


def generate_recommendations(frame: pd.DataFrame) -> pd.DataFrame:
    """Suggest review actions and estimate potential savings from explicit heuristics.

    Only EC2/RDS low-CPU and low-usage EBS review flags receive illustrative
    estimates. Other recommendations are review-only and receive no savings
    estimate. All estimates are based on observed spend and are not verified.
    """
    columns = [
        "Resource_ID",
        "Service",
        "Region",
        "Observed_Cost_USD",
        "Estimated_Monthly_Savings_USD",
        "Recommendation",
        "Assumption",
    ]
    if frame.empty:
        return pd.DataFrame(columns=columns)

    working = frame.copy()
    working["Date"] = pd.to_datetime(working["Date"], errors="coerce")
    working = working.dropna(subset=["Date"])
    observed_days = working["Date"].dt.normalize().nunique()
    if not observed_days:
        return pd.DataFrame(columns=columns)

    rows = []

    def add(resource: str, service: str, region: str, cost: float, rate: float, text: str, assumption: str):
        rows.append(
            {
                "Resource_ID": resource,
                "Service": service,
                "Region": region,
                "Observed_Cost_USD": round(cost, 2),
                "Estimated_Monthly_Savings_USD": round(
                    _monthly_run_rate(cost, observed_days) * rate, 2
                ),
                "Recommendation": text,
                "Assumption": assumption,
            }
        )

    compute = working[working["Service"].isin(["EC2", "RDS"])]
    for (resource, service, region), group in compute.groupby(
        ["Resource_ID", "Service", "Region"]
    ):
        mean_cpu = float(group["CPU_Utilization"].mean())
        cost = float(group["Cost_USD"].sum())
        if mean_cpu < LOW_CPU_THRESHOLD_PCT and cost > 0:
            add(
                resource,
                service,
                region,
                cost,
                0.20,
                f"Investigate low-CPU {service} resource for right-sizing.",
                f"Illustrative {LOW_CPU_SAVINGS_RATE:.0%} of its 30-day run-rate; "
                "validate workload and sizing first.",
            )

    # S3's supplied usage-hour field does not measure storage access or idleness.
    storage = working[working["Service"] == "EBS"]
    for (resource, service, region), group in storage.groupby(
        ["Resource_ID", "Service", "Region"]
    ):
        usage = float(group["Usage_Hours"].mean())
        cost = float(group["Cost_USD"].sum())
        if usage < LOW_USAGE_HOURS_THRESHOLD and cost > 0:
            add(
                resource,
                service,
                region,
                cost,
                LOW_USAGE_SAVINGS_RATE,
                "Review EBS activity and attachment status before considering changes.",
                f"Illustrative {LOW_USAGE_SAVINGS_RATE:.0%} of its 30-day run-rate; "
                "low recorded hours are only a review signal, and storage size alone "
                "does not establish that a volume is unused.",
            )

    services = working.groupby("Service")["Cost_USD"].sum().sort_values(ascending=False)
    if len(services):
        expensive_services = services.head(min(2, len(services)))
        for service, cost in expensive_services.items():
            add(
                f"{service} service total",
                service,
                "Multiple",
                float(cost),
                0.0,
                f"Review {service} usage drivers and pricing for the highest observed spend.",
                "Review-only flag; no savings are assumed without resource-level evidence.",
            )

    anomalies = working[working.get("Is_Anomaly", pd.Series(False, index=working.index))]
    for _, row in anomalies.nlargest(10, "Cost_USD").iterrows():
        add(
            str(row["Resource_ID"]),
            str(row["Service"]),
            str(row["Region"]),
            float(row["Cost_USD"]),
            0.0,
            "Investigate unusual billing activity before making resource changes.",
            "Review-only flag; anomalous charges are not counted as recoverable savings.",
        )

    result = pd.DataFrame(rows, columns=columns)
    return result.sort_values(
        ["Estimated_Monthly_Savings_USD", "Observed_Cost_USD"], ascending=False
    ).reset_index(drop=True)
