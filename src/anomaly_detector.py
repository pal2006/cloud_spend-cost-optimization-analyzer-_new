"""Service-aware billing anomaly detection using Isolation Forest."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


FEATURE_COLUMNS = [
    "Cost_USD",
    "Usage_Hours",
    "CPU_Utilization",
    "Storage_Usage_GB",
]


def detect_anomalies(
    frame: pd.DataFrame,
    *,
    contamination: float = 0.035,
    random_state: int = 42,
    min_records_per_service: int = 10,
) -> pd.DataFrame:
    """Label unusual rows within each service to reduce cross-service bias."""
    if not 0 < contamination <= 0.5:
        raise ValueError("contamination must be greater than 0 and at most 0.5.")

    result = frame.copy()
    result["Is_Anomaly"] = False
    result["Anomaly_Score"] = 0.0

    for service, indices in result.groupby("Service").groups.items():
        group = result.loc[indices, FEATURE_COLUMNS].copy()
        group = group.replace([np.inf, -np.inf], np.nan).fillna(0)
        if len(group) < min_records_per_service:
            continue

        # Log scaling keeps high-cost services from dominating the feature space.
        model_features = group.copy()
        for column in ["Cost_USD", "Usage_Hours", "Storage_Usage_GB"]:
            model_features[column] = np.log1p(model_features[column].clip(lower=0))
        model = IsolationForest(
            n_estimators=150,
            contamination=contamination,
            random_state=random_state,
        )
        predictions = model.fit_predict(model_features)
        result.loc[indices, "Is_Anomaly"] = predictions == -1
        result.loc[indices, "Anomaly_Score"] = -model.score_samples(model_features)

    return result.sort_values("Anomaly_Score", ascending=False).reset_index(drop=True)
