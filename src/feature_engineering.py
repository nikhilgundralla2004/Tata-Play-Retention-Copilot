
"""Part B: create assignment-compliant churn features."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SUBS = ROOT / "data" / "clean" / "subscribers.csv"
RECH = ROOT / "data" / "clean" / "recharges.csv"
OUT = ROOT / "data" / "clean" / "churn_features.csv"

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


def main():
    if not SUBS.exists() or not RECH.exists():
        raise FileNotFoundError(
            "Cleaned subscribers.csv and recharges.csv are required."
        )

    subscribers = pd.read_csv(SUBS)
    recharges = pd.read_csv(RECH)

    required_sub = {
        "subscriber_id", "churned",
        *NUMERIC_FEATURES[:9],
        *CATEGORICAL_FEATURES,
    }

    required_rech = {
        "subscriber_id", "recharge_date", "status"
    }

    missing_sub = required_sub - set(subscribers.columns)
    missing_rech = required_rech - set(recharges.columns)

    if missing_sub:
        raise ValueError(
            f"Missing subscriber columns: {sorted(missing_sub)}"
        )

    if missing_rech:
        raise ValueError(
            f"Missing recharge columns: {sorted(missing_rech)}"
        )

    subscribers["subscriber_id"] = (
        subscribers["subscriber_id"].astype(str)
    )
    recharges["subscriber_id"] = (
        recharges["subscriber_id"].astype(str)
    )

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"],
        errors="coerce"
    )

    recharges["status"] = (
        recharges["status"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Use only recharge events known by the prediction cutoff.
    history = recharges.loc[
        recharges["recharge_date"].notna()
        & (recharges["recharge_date"] <= CUTOFF)
    ].copy()

    # Six-month recharge counts: 1 October 2025 to 31 March 2026.
    six_month_history = history.loc[
        history["recharge_date"] >= SIX_MONTH_START
    ].copy()

    six_month_counts = (
        six_month_history
        .groupby("subscriber_id")
        .agg(
            n_success_6m=(
                "status",
                lambda values: (values == "success").sum()
            ),
            n_failed_6m=(
                "status",
                lambda values: (values == "failed").sum()
            ),
        )
    )

    # Recency is measured from the last successful recharge.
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

    # Start with the subscriber-level source data.
    result = subscribers[
        ["subscriber_id"]
        + NUMERIC_FEATURES[:9]
        + CATEGORICAL_FEATURES
        + ["churned"]
    ].copy()

    # Add recharge features.
    result = result.join(
        six_month_counts,
        on="subscriber_id"
    )

    result = result.join(
        recency,
        on="subscriber_id"
    )

    # No recharge events means zero counts.
    result[["n_success_6m", "n_failed_6m"]] = (
        result[["n_success_6m", "n_failed_6m"]]
        .fillna(0)
        .astype(int)
    )

    # Keep recency missing when no successful recharge exists.
    result["recency_days"] = pd.to_numeric(
        result["recency_days"],
        errors="coerce"
    )

    result["churned"] = pd.to_numeric(
        result["churned"],
        errors="raise"
    ).astype(int)

    if not result["churned"].isin([0, 1]).all():
        raise ValueError("churned must contain only 0 and 1.")

    # Preserve the exact assignment feature order.
    result = result[
        ["subscriber_id"]
        + NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
        + ["churned"]
    ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT, index=False)

    print("\nPART B FEATURE ENGINEERING")
    print("Saved:", OUT.relative_to(ROOT))
    print("Shape:", result.shape)
    print("Numeric features:", len(NUMERIC_FEATURES))
    print("Categorical features:", len(CATEGORICAL_FEATURES))
    print("Target counts:")
    print(result["churned"].value_counts().sort_index())
    print("\nMissing feature values:")
    print(result[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
          .isna().sum().to_string())
    print("\nRecharge cutoff:", CUTOFF.date())
    print("Six-month window:", SIX_MONTH_START.date(), "to", CUTOFF.date())


if __name__ == "__main__":
    main()
