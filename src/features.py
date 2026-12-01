"""Shared Part B feature calculations for subscriber-level scoring."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SUBS = ROOT / "data" / "clean" / "subscribers.csv"
RECH = ROOT / "data" / "clean" / "recharges.csv"

CUTOFF = pd.Timestamp("2026-03-31")
SIX_MONTH_START = pd.Timestamp("2025-10-01")

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_feature_frame():
    """Build the complete subscriber feature frame using the Part B cutoff and windows."""
    if not SUBS.exists() or not RECH.exists():
        raise FileNotFoundError(
            "Cleaned subscribers.csv and recharges.csv are required."
        )

    subscribers = pd.read_csv(SUBS)
    recharges = pd.read_csv(RECH)

    required_subscriber_columns = [
        "subscriber_id",
        "churned",
        "tenure_months",
        "age",
        "add_on_count",
        "monthly_recharge_inr",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d",
        "city",
        "plan_id",
        "payment_mode",
        "auto_renew",
    ]

    required_recharge_columns = [
        "subscriber_id",
        "recharge_date",
        "status",
    ]

    missing_subscribers = (
        set(required_subscriber_columns) - set(subscribers.columns)
    )
    missing_recharges = (
        set(required_recharge_columns) - set(recharges.columns)
    )

    if missing_subscribers:
        raise ValueError(
            f"Missing subscriber columns: {sorted(missing_subscribers)}"
        )

    if missing_recharges:
        raise ValueError(
            f"Missing recharge columns: {sorted(missing_recharges)}"
        )

    subscribers["subscriber_id"] = (
        subscribers["subscriber_id"].astype(str)
    )
    recharges["subscriber_id"] = (
        recharges["subscriber_id"].astype(str)
    )

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"],
        errors="coerce",
    )

    recharges["status"] = (
        recharges["status"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    history = recharges.loc[
        recharges["recharge_date"].notna()
        & (recharges["recharge_date"] <= CUTOFF)
    ].copy()

    six_month_history = history.loc[
        history["recharge_date"] >= SIX_MONTH_START
    ]

    counts = six_month_history.groupby("subscriber_id").agg(
        n_success_6m=(
            "status",
            lambda values: (values == "success").sum(),
        ),
        n_failed_6m=(
            "status",
            lambda values: (values == "failed").sum(),
        ),
    )

    successful_history = history.loc[
        history["status"] == "success"
    ]

    last_success = (
        successful_history
        .groupby("subscriber_id")["recharge_date"]
        .max()
    )

    recency = (
        CUTOFF - last_success
    ).dt.days.rename("recency_days")

    result = subscribers[
        ["subscriber_id"]
        + NUMERIC_FEATURES[:9]
        + CATEGORICAL_FEATURES
        + ["churned"]
    ].copy()

    result = result.join(counts, on="subscriber_id")
    result = result.join(recency, on="subscriber_id")

    result[["n_success_6m", "n_failed_6m"]] = (
        result[["n_success_6m", "n_failed_6m"]]
        .fillna(0)
        .astype(int)
    )

    result["recency_days"] = pd.to_numeric(
        result["recency_days"],
        errors="coerce",
    )

    result["churned"] = pd.to_numeric(
        result["churned"],
        errors="raise",
    ).astype(int)

    return result[
        ["subscriber_id"] + MODEL_FEATURES + ["churned"]
    ]


def get_subscriber_features(subscriber_id):
    """Return one subscriber's model-ready feature row, excluding the target column."""
    frame = build_feature_frame()

    matches = frame.loc[
        frame["subscriber_id"] == str(subscriber_id)
    ]

    if matches.empty:
        raise KeyError(
            f"Subscriber {subscriber_id} was not found in cleaned data."
        )

    return matches[MODEL_FEATURES].iloc[[0]].copy()
