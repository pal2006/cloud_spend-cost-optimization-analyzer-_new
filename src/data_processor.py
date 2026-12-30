"""Load, validate, and generate simulated cloud billing data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "cloud_billing.csv"
REQUIRED_COLUMNS = [
    "Date",
    "Service",
    "Resource_ID",
    "Region",
    "Usage_Hours",
    "CPU_Utilization",
    "Storage_Usage_GB",
    "Cost_USD",
]
NUMERIC_COLUMNS = [
    "Usage_Hours",
    "CPU_Utilization",
    "Storage_Usage_GB",
    "Cost_USD",
]
SERVICES = ["EC2", "S3", "RDS", "Lambda", "CloudWatch", "EBS"]
REGIONS = ["us-east-1", "us-west-2", "eu-west-1", "ap-southeast-1"]


def load_billing_data(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load a billing CSV and validate its schema and values."""
    data_path = Path(path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Billing dataset not found: {data_path}")

    frame = pd.read_csv(data_path)
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing_columns:
        raise ValueError(
            "Billing dataset is missing required columns: "
            + ", ".join(missing_columns)
        )

    frame = frame.loc[:, REQUIRED_COLUMNS].copy()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    invalid_rows = frame["Date"].isna() | frame["Cost_USD"].isna()
    if invalid_rows.any():
        frame = frame.loc[~invalid_rows].copy()
    if frame.empty:
        raise ValueError("Billing dataset contains no rows with a valid date and cost.")

    for column in ["Usage_Hours", "CPU_Utilization", "Storage_Usage_GB"]:
        frame[column] = frame[column].fillna(0).clip(lower=0)
    frame["Cost_USD"] = frame["Cost_USD"].clip(lower=0)
    frame["CPU_Utilization"] = frame["CPU_Utilization"].clip(upper=100)
    for column in ["Service", "Resource_ID", "Region"]:
        frame[column] = frame[column].fillna("Unknown").astype(str).str.strip()

    return frame.sort_values("Date").reset_index(drop=True)


def create_simulated_billing_data(
    output_path: str | Path = DEFAULT_DATA_PATH,
    *,
    seed: int = 42,
    start_date: str = "2025-01-01",
    days: int = 180,
    records_per_day: int = 6,
) -> pd.DataFrame:
    """Write deterministic, explicitly simulated billing records to CSV."""
    if days < 1 or records_per_day < 1:
        raise ValueError("days and records_per_day must both be positive.")

    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=days, freq="D")
    services = rng.choice(SERVICES, size=days * records_per_day)
    rows = []

    for index, service in enumerate(services):
        date = dates[index // records_per_day]
        usage_hours = float(rng.uniform(0.5, 24))
        cpu = float(rng.uniform(2, 85))
        storage = float(rng.uniform(5, 500))
        resource_id = f"{service.lower()}-{(index % 90) + 1:03d}"
        region = str(rng.choice(REGIONS))

        if service == "EC2":
            usage_hours = float(rng.uniform(8, 24))
            storage = float(rng.uniform(20, 250))
            cost = usage_hours * float(rng.uniform(0.08, 0.24)) + storage * 0.015
        elif service == "S3":
            usage_hours = float(rng.uniform(0, 3))
            cpu = 0.0
            storage = float(rng.uniform(50, 1800))
            cost = storage * 0.023 + usage_hours * 0.03
        elif service == "RDS":
            usage_hours = float(rng.uniform(10, 24))
            storage = float(rng.uniform(20, 800))
            cost = usage_hours * float(rng.uniform(0.12, 0.38)) + storage * 0.115
        elif service == "Lambda":
            usage_hours = float(rng.uniform(0.01, 4))
            cpu = float(rng.uniform(1, 45))
            storage = float(rng.uniform(0, 10))
            cost = usage_hours * float(rng.uniform(0.02, 0.3)) + 0.15
        elif service == "CloudWatch":
            usage_hours = float(rng.uniform(0.1, 12))
            cpu = 0.0
            storage = float(rng.uniform(1, 100))
            cost = storage * 0.08 + usage_hours * 0.025
        else:  # EBS
            usage_hours = float(rng.uniform(0, 12))
            cpu = 0.0
            storage = float(rng.uniform(10, 700))
            cost = storage * 0.08 + usage_hours * 0.01

        rows.append(
            {
                "Date": date,
                "Service": service,
                "Resource_ID": resource_id,
                "Region": region,
                "Usage_Hours": round(usage_hours, 2),
                "CPU_Utilization": round(cpu, 2),
                "Storage_Usage_GB": round(storage, 2),
                "Cost_USD": round(cost * float(rng.uniform(0.9, 1.12)), 2),
                "Dataset_Type": "SIMULATED_NOT_ACTUAL_AWS_BILLING",
            }
        )

    frame = pd.DataFrame(rows)
    # Inject a small set of explicit billing spikes for anomaly-detection demos.
    spike_count = min(len(frame), max(8, len(frame) // 100))
    spike_indexes = rng.choice(frame.index, size=spike_count, replace=False)
    frame.loc[spike_indexes, "Cost_USD"] = (
        frame.loc[spike_indexes, "Cost_USD"] * rng.uniform(5, 11, len(spike_indexes))
    ).round(2)
    frame["Date"] = frame["Date"].dt.strftime("%Y-%m-%d")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    return frame
