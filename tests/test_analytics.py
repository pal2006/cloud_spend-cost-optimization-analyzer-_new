"""Focused tests for CloudSpend's data and analytics behavior."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.anomaly_detector import detect_anomalies
from src.cost_analyzer import average_daily_cost, monthly_cost, service_cost, total_cost
from src.data_processor import REQUIRED_COLUMNS, create_simulated_billing_data, load_billing_data
from src.forecasting import project_monthly_spend
from src.optimizer import generate_recommendations


class CloudSpendAnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            [
                ["2025-01-01", "EC2", "ec2-idle", "us-east-1", 12, 5, 80, 10.0],
                ["2025-01-01", "EBS", "ebs-idle", "us-east-1", 0, 0, 100, 8.0],
                ["2025-01-02", "EC2", "ec2-busy", "us-west-2", 20, 72, 80, 20.0],
                ["2025-02-01", "S3", "s3-1", "eu-west-1", 1, 0, 500, 5.0],
            ],
            columns=REQUIRED_COLUMNS,
        )
        self.frame["Date"] = pd.to_datetime(self.frame["Date"])

    def test_dataset_generation_and_loading(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "data" / "billing.csv"
            created = create_simulated_billing_data(path, days=30, records_per_day=6)
            loaded = load_billing_data(path)
            self.assertEqual(len(created), 180)
            self.assertEqual(len(loaded), 180)
            self.assertEqual(set(loaded["Service"]), {"EC2", "S3", "RDS", "Lambda", "CloudWatch", "EBS"})
            self.assertEqual(list(loaded.columns), REQUIRED_COLUMNS)

    def test_small_simulated_dataset_is_supported(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "small.csv"
            created = create_simulated_billing_data(path, days=1, records_per_day=2)
            self.assertEqual(len(created), 2)

    def test_cost_calculations(self):
        self.assertEqual(total_cost(self.frame), 43.0)
        self.assertEqual(average_daily_cost(self.frame), 43.0 / 3)
        self.assertEqual(len(monthly_cost(self.frame)), 2)
        self.assertEqual(service_cost(self.frame).iloc[0]["Service"], "EC2")

    def test_anomaly_detection_is_reproducible_and_returns_labels(self):
        repeated = pd.concat([self.frame] * 8, ignore_index=True)
        repeated["Test_Record"] = "baseline"
        repeated.loc[0, "Test_Record"] = "injected-spike"
        repeated.loc[0, "Cost_USD"] = 1000
        first = detect_anomalies(repeated)
        second = detect_anomalies(repeated)
        self.assertEqual(first["Is_Anomaly"].tolist(), second["Is_Anomaly"].tolist())
        spike = first[first["Test_Record"] == "injected-spike"].iloc[0]
        self.assertTrue(spike["Is_Anomaly"])
        self.assertGreater(spike["Anomaly_Score"], 0)

    def test_optimizer_thresholds_and_monthly_savings_assumptions(self):
        recommendations = generate_recommendations(self.frame)
        text = " ".join(recommendations["Recommendation"].tolist())
        self.assertIn("low-CPU EC2", text)
        self.assertIn("attachment status", text)
        self.assertIn("storage size alone", " ".join(recommendations["Assumption"].tolist()))
        self.assertIn("Assumption", recommendations.columns)
        by_resource = recommendations.set_index("Resource_ID")
        self.assertAlmostEqual(
            by_resource.loc["ec2-idle", "Estimated_Monthly_Savings_USD"], 20.0
        )
        self.assertAlmostEqual(
            by_resource.loc["ebs-idle", "Estimated_Monthly_Savings_USD"], 24.0
        )
        self.assertNotIn("s3-1", recommendations["Resource_ID"].tolist())
        self.assertEqual(
            by_resource.loc["EC2 service total", "Estimated_Monthly_Savings_USD"],
            0.0,
        )

    def test_compute_at_cpu_threshold_does_not_get_low_cpu_estimate(self):
        frame = self.frame[self.frame["Resource_ID"] == "ec2-idle"].copy()
        frame["CPU_Utilization"] = 20.0
        recommendations = generate_recommendations(frame)
        self.assertNotIn(
            "Investigate low-CPU EC2 resource for right-sizing.",
            recommendations["Recommendation"].tolist(),
        )
        self.assertEqual(
            recommendations.loc[
                recommendations["Resource_ID"] == "EC2 service total",
                "Estimated_Monthly_Savings_USD",
            ].iloc[0],
            0.0,
        )

    def test_budget_projection_uses_latest_month_daily_run_rate(self):
        result = project_monthly_spend(self.frame, monthly_budget=100)
        self.assertEqual(result["month"], "February 2025")
        self.assertEqual(result["actual_spend"], 5)
        self.assertEqual(result["observed_days"], 1)
        self.assertEqual(result["projected_spend"], 140)
        self.assertEqual(result["remaining_budget"], 95)
        self.assertEqual(result["budget_utilization_pct"], 5)
        self.assertFalse(result["budget_exceeded"])
        self.assertGreater(result["remaining_budget"], 0)
        over_budget = project_monthly_spend(self.frame, monthly_budget=3)
        self.assertTrue(over_budget["budget_exceeded"])
        self.assertAlmostEqual(over_budget["budget_utilization_pct"], 5 / 3 * 100)

    def test_budget_rejects_non_finite_values(self):
        with self.assertRaises(ValueError):
            project_monthly_spend(self.frame, monthly_budget=float("nan"))
        with self.assertRaises(ValueError):
            project_monthly_spend(self.frame, monthly_budget=float("inf"))

    def test_forecast_counts_calendar_days_between_sparse_filtered_records(self):
        extra_record = self.frame.iloc[[3]].copy()
        extra_record["Date"] = pd.Timestamp("2025-02-05")
        extra_record["Cost_USD"] = 15.0
        sparse_month = pd.concat([self.frame, extra_record], ignore_index=True)
        result = project_monthly_spend(sparse_month, monthly_budget=100)
        self.assertEqual(result["month"], "February 2025")
        self.assertEqual(result["actual_spend"], 20.0)
        self.assertEqual(result["observed_days"], 5)
        self.assertEqual(result["projected_spend"], 112.0)


if __name__ == "__main__":
    unittest.main()
