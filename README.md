# CloudSpend

CloudSpend is a lightweight FinOps-style dashboard for exploring simulated AWS-style billing records. It combines cost summaries, service-aware anomaly detection, transparent optimization review heuristics, and a monthly budget run-rate projection in a Streamlit app.

> **Simulation only:** the included data is synthetic and does not represent actual AWS billing. CloudSpend does not connect to, monitor, or change AWS resources.

## Problem statement

Cloud bills can be difficult to interpret at a glance. This MVP demonstrates how a team could organize usage and cost data, identify records worth investigating, and prioritize potential efficiency reviews without connecting to a paid cloud service.

## Features

- Date, region, and service filters.
- Total and average daily spend, daily and monthly trends, and service breakdowns.
- Reproducible, per-service Scikit-learn Isolation Forest anomaly labels.
- Heuristic review recommendations for EC2/RDS below 20% average CPU, EBS with fewer than 2 recorded usage hours on average, the highest-spend services, and unusual activity. Storage size alone is never treated as proof a volume is unused.
- Explicitly assumption-based potential monthly estimates: 20% of low-CPU compute and 30% of low-usage EBS 30-day run-rate. Other review prompts receive no savings estimate. Estimates are not verified or realized savings.
- Monthly budget utilization, remaining budget, over-budget warning, and a daily-run-rate projection for the latest calendar month in the filtered data. Earlier months in a multi-month selection are not added to that month's budget comparison.
- CSV download for filtered billing records and detected anomalies.
- Readable, responsive dashboard styling with high-contrast sidebar controls, captions, KPI labels, and expandable sections.

## Technology stack

Python, Pandas, NumPy, Scikit-learn, Plotly, and Streamlit.

## Architecture and workflow

1. `src/data_processor.py` loads and validates the supplied CSV. Its deterministic generator is available for creating a separate sample; the dashboard does not regenerate or overwrite the checked-in dataset.
2. `src/cost_analyzer.py` computes daily, monthly, service-level, average, and rolling-trend summaries.
3. `src/anomaly_detector.py` log-scales cost and usage features and fits a fixed-seed Isolation Forest independently per service. Services with fewer than 10 records are left unclassified.
4. `src/optimizer.py` applies explicit utilization thresholds and reports heuristic recommendations separately from any potential savings estimate.
5. `src/forecasting.py` compares filtered spend from the latest visible calendar month with one monthly budget, then projects that month from its observed daily average across the calendar-day span between its first and last filtered records.
6. `app.py` provides filters, KPI cards, Plotly charts, anomaly and recommendation tables, budget monitoring, and CSV exports.

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
```

Activate it:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS/Linux
source .venv/bin/activate
```

Install dependencies (Scikit-learn is constrained below 1.8 for compatibility):

```bash
python -m pip install -r requirements.txt
```

## Run the dashboard

From the project root:

```bash
streamlit run app.py
```

## Dataset

`data/cloud_billing.csv` contains 1,080 deterministic simulated records over six months (January–June 2025), across EC2, S3, RDS, Lambda, CloudWatch, and EBS. Fields include date, service, resource ID, region, usage hours, CPU utilization, storage usage, cost in USD, and a `Dataset_Type` label (`SIMULATED_NOT_ACTUAL_AWS_BILLING`). A small subset of records has deliberately inflated charges for anomaly-detection demonstrations. The dashboard reads this supplied file and does not replace it.

Recreate it (overwriting the sample CSV) with:

```bash
python -c "from src.data_processor import create_simulated_billing_data; create_simulated_billing_data()"
```

## Tests

Run the focused unit tests:

```bash
python -m unittest discover -s tests -v
```

## Screenshots

Add dashboard screenshots here after launching the app.

## Limitations and future improvements

- Data is synthetic; anomaly flags and cost patterns are demonstration-only.
- Isolation Forest can flag legitimate workload changes and is not an incident verdict.
- Synthetic CPU/usage fields do not establish that a resource is safe to resize, delete, detach, or change. Validate activity, dependencies, and workload requirements independently.
- EBS recorded usage hours are only a review signal; storage volume/GB alone does not establish that it is unattached or unused. No storage-access or attachment metrics are included.
- Potential savings use illustrative percentages and observed spend; they are not validated against provider pricing, negotiated rates, workload behavior, or operational requirements.
- The monthly projection extrapolates the latest visible month's filtered daily average over the calendar-day span between its first and last records. With sparse records or a partial-month date filter, this span is an approximation of observation coverage; the projection is not a full-month actual or a financial forecast.
- Isolation Forest flags unusual records for investigation; legitimate workload changes can also be flagged. Small service samples are not classified.
- Future work could add billing exports with richer utilization/attachment metrics, more granular pricing context, configurable detection thresholds, and user-authenticated deployments.
