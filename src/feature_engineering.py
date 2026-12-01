"""Part B, Task 1: create leakage-aware subscriber features."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUBS = ROOT / "data" / "clean" / "subscribers.csv"
RECH = ROOT / "data" / "clean" / "recharges.csv"
OUT = ROOT / "data" / "clean" / "churn_features.csv"
CUTOFF = pd.Timestamp("2026-03-31")


def main():
    if not SUBS.exists() or not RECH.exists():
        raise FileNotFoundError(
            "Cleaned inputs are missing. Run Part A first: "
            "python src/clean_subscribers.py and python src/clean_recharges.py"
        )

    subscribers = pd.read_csv(SUBS)
    recharges = pd.read_csv(RECH)

    required_sub = {"subscriber_id", "churned"}
    required_rech = {"subscriber_id", "recharge_date", "amount_inr", "status"}
    if not required_sub.issubset(subscribers.columns):
        raise ValueError(f"subscribers.csv must contain {sorted(required_sub)}")
    if not required_rech.issubset(recharges.columns):
        raise ValueError(f"recharges.csv must contain {sorted(required_rech)}")

    subscribers["subscriber_id"] = subscribers["subscriber_id"].astype(str)
    recharges["subscriber_id"] = recharges["subscriber_id"].astype(str)
    recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"], errors="coerce")
    recharges["amount_inr"] = pd.to_numeric(
        recharges["amount_inr"].astype(str).str.replace(r"[^0-9.]", "", regex=True),
        errors="coerce"
    )
    recharges["status"] = recharges["status"].astype(str).str.strip().str.lower()

    # Only recharge events known by the 31 March 2026 prediction cutoff.
    history = recharges.loc[
        recharges["recharge_date"].notna()
        & (recharges["recharge_date"] <= CUTOFF)
    ].copy()

    history["is_success"] = history["status"].eq("success").astype(int)
    history["is_failed"] = history["status"].eq("failed").astype(int)
    history["is_pending"] = history["status"].eq("pending").astype(int)
    history["successful_amount"] = history["amount_inr"].where(
        history["is_success"].eq(1), 0
    )

    agg = history.groupby("subscriber_id").agg(
        recharge_count=("status", "size"),
        successful_recharge_count=("is_success", "sum"),
        failed_recharge_count=("is_failed", "sum"),
        pending_recharge_count=("is_pending", "sum"),
        successful_recharge_amount_inr=("successful_amount", "sum"),
        last_recharge_date=("recharge_date", "max"),
    ).reset_index()

    success_avg = (
        history.loc[history["is_success"].eq(1)]
        .groupby("subscriber_id")["amount_inr"].mean()
    )
    agg["average_successful_recharge_inr"] = agg["subscriber_id"].map(success_avg)
    agg["days_since_last_recharge"] = (CUTOFF - agg["last_recharge_date"]).dt.days.clip(lower=0)
    agg["successful_recharge_ratio"] = (
        agg["successful_recharge_count"] / agg["recharge_count"].replace(0, pd.NA)
    )
    agg = agg.drop(columns=["last_recharge_date"])

    data = subscribers.merge(agg, on="subscriber_id", how="left")
    count_cols = [
        "recharge_count", "successful_recharge_count", "failed_recharge_count",
        "pending_recharge_count", "successful_recharge_amount_inr"
    ]
    data[count_cols] = data[count_cols].fillna(0)

    # Target/future/leakage-sensitive fields must never become predictors.
    target = pd.to_numeric(data["churned"], errors="coerce")
    if target.isna().any() or not set(target.unique()).issubset({0, 1}):
        raise ValueError("churned must contain only 0 and 1.")

    drop_cols = ["churned", "next_cycle_recharge_inr", "closure_request_logged"]
    features = data.drop(columns=drop_cols, errors="ignore")
    result = features.copy()
    result["churned"] = target.astype(int)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT, index=False)
    print(f"Saved {OUT.relative_to(ROOT)}")
    print(f"Rows: {len(result):,}; predictors: {result.shape[1] - 1}")
    print("Churn target counts:")
    print(result["churned"].value_counts().sort_index().to_string())
    print(f"Recharge history cutoff: {CUTOFF.date()}")


if __name__ == "__main__":
    main()
