"""Shared Part B feature building, imported by Part B and by the Part D copilot."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CUTOFF = pd.Timestamp("2026-03-31")
WINDOW_START = pd.Timestamp("2025-10-01")

NUMERIC_FEATURES = [
    "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
    "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d", "n_success_6m", "n_failed_6m",
    "recency_days",
]
CATEGORICAL_FEATURES = ["city", "plan_id", "payment_mode", "auto_renew"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_feature_frame(subscribers, recharges):
    """Return subscriber_id, the 16 model features and churned (if present).

    Recharge features use only events up to the 2026-03-31 cutoff. Counts are 0
    for subscribers with no rows; recency_days stays missing with no success.
    """
    history = recharges.copy()
    history["recharge_date"] = pd.to_datetime(history["recharge_date"])
    history = history[history["recharge_date"] <= CUTOFF]
    window = history[history["recharge_date"] >= WINDOW_START]

    n_success = window[window["status"] == "success"].groupby("subscriber_id").size()
    n_failed = window[window["status"] == "failed"].groupby("subscriber_id").size()
    last_success = history[history["status"] == "success"].groupby("subscriber_id")["recharge_date"].max()

    frame = subscribers.copy()
    ids = frame["subscriber_id"]
    frame["n_success_6m"] = ids.map(n_success).fillna(0).astype(int)
    frame["n_failed_6m"] = ids.map(n_failed).fillna(0).astype(int)
    frame["recency_days"] = ids.map((CUTOFF - last_success).dt.days)

    for column in NUMERIC_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    columns = ["subscriber_id"] + MODEL_FEATURES
    if "churned" in frame.columns:
        columns.append("churned")
    return frame[columns]
