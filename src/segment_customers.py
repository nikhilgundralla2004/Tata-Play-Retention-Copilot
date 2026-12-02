
"""Part C: customer segmentation using the three required features."""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "clean" / "churn_features.csv"
OUT = ROOT / "outputs"

CLUSTER_FEATURES = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
]

FINAL_K = 4
SEED = 42


def main():
    if not FEATURES.exists():
        raise FileNotFoundError(
            "Run Part A and Part B feature engineering first."
        )

    OUT.mkdir(exist_ok=True)

    df = pd.read_csv(FEATURES)

    required = (
        ["subscriber_id", "churned"] + CLUSTER_FEATURES
    )

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    X = df[CLUSTER_FEATURES].copy()

    if X.isna().any().any():
        raise ValueError(
            "Clustering features contain missing values."
        )

    # ---------------------------------------------------------
    # 1. STANDARDIZE THE THREE CLUSTERING FEATURES
    # ---------------------------------------------------------

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("\nPART C: CUSTOMER SEGMENTATION")
    print("Subscribers:", len(df))
    print("Features:", CLUSTER_FEATURES)

    # ---------------------------------------------------------
    # 2. EVALUATE K FROM 2 THROUGH 8
    # ---------------------------------------------------------

    evaluation_rows = []

    print("\nK-MEANS EVALUATION")

    for k in range(2, 9):
        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=SEED,
        )

        labels = model.fit_predict(X_scaled)

        inertia = float(model.inertia_)
        silhouette = float(
            silhouette_score(X_scaled, labels)
        )

        evaluation_rows.append({
            "k": k,
            "inertia": inertia,
            "silhouette_score": silhouette,
        })

    evaluation = pd.DataFrame(evaluation_rows)

    print(evaluation.round(4).to_string(index=False))

    evaluation.to_csv(
        OUT / "cluster_evaluation.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # 3. FIT THE FINAL K=4 MODEL
    # ---------------------------------------------------------

    kmeans = KMeans(
        n_clusters=FINAL_K,
        n_init=10,
        random_state=SEED,
    )

    cluster_ids = kmeans.fit_predict(X_scaled)

    result = df[
        ["subscriber_id", "churned"] + CLUSTER_FEATURES
    ].copy()

    result["segment_id"] = cluster_ids

    # ---------------------------------------------------------
    # 4. PROFILE THE FOUR SEGMENTS
    # ---------------------------------------------------------

    profile = result.groupby("segment_id").agg(
        subscriber_count=("subscriber_id", "count"),
        mean_tenure_months=("tenure_months", "mean"),
        mean_weekly_hours=("hours_watched_per_week", "mean"),
        mean_monthly_recharge_inr=(
            "monthly_recharge_inr", "mean"
        ),
        churn_rate=("churned", "mean"),
        churned_subscribers=("churned", "sum"),
    ).reset_index()

    profile["churn_rate_percent"] = (
        profile["churn_rate"] * 100
    )

    # ---------------------------------------------------------
    # 5. ASSIGN BUSINESS-FRIENDLY SEGMENT NAMES
    # ---------------------------------------------------------

    # First identify the highest-churn segment.
    at_risk_id = int(
        profile.sort_values(
            "churn_rate",
            ascending=False,
        ).iloc[0]["segment_id"]
    )

    # Identify the highest-recharge segment among the remaining ones.
    remaining = profile.loc[
        profile["segment_id"] != at_risk_id
    ]

    premium_id = int(
        remaining.sort_values(
            "mean_monthly_recharge_inr",
            ascending=False,
        ).iloc[0]["segment_id"]
    )

    names = {
        at_risk_id: "At-Risk",
        premium_id: "Premium",
    }

    # Name the remaining segments by their viewing engagement.
    remaining = profile.loc[
        ~profile["segment_id"].isin(
            [at_risk_id, premium_id]
        )
    ].sort_values(
        "mean_weekly_hours",
        ascending=False,
    )

    remaining_ids = remaining["segment_id"].tolist()

    if len(remaining_ids) >= 1:
        names[int(remaining_ids[0])] = "Engaged"

    if len(remaining_ids) >= 2:
        names[int(remaining_ids[1])] = "Value"

    result["segment_name"] = result[
        "segment_id"
    ].map(names)

    profile["segment_name"] = profile[
        "segment_id"
    ].map(names)

    print("\nFINAL SEGMENT PROFILES (K=4)")
    print(
        profile[
            [
                "segment_id",
                "segment_name",
                "subscriber_count",
                "mean_tenure_months",
                "mean_weekly_hours",
                "mean_monthly_recharge_inr",
                "churn_rate_percent",
            ]
        ].round(2).to_string(index=False)
    )

    actions = {
        "At-Risk": "Onboarding call and auto-renew setup in the first months",
        "Premium": "Priority service and loyalty benefits",
        "Engaged": "Offer an HD or Premium upgrade",
        "Value": "Low-cost add-on bundles and recharge reminders",
    }
    profile["recommended_action"] = profile["segment_name"].map(actions)
    print("\nRECOMMENDED ACTIONS")
    print(profile[["segment_name", "recommended_action"]].to_string(index=False))

    profile.to_csv(
        OUT / "segment_profiles.csv",
        index=False,
    )

    # Exact required output columns.
    result[
        ["subscriber_id", "segment_id", "segment_name"]
    ].to_csv(
        OUT / "segments.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # 6. NEW SUBSCRIBER ASSIGNMENT EXAMPLE
    # ---------------------------------------------------------

    new_subscriber = pd.DataFrame([{
        "tenure_months": 4,
        "hours_watched_per_week": 15,
        "monthly_recharge_inr": 520,
    }])[CLUSTER_FEATURES]

    new_scaled = scaler.transform(new_subscriber)

    # Calculate Euclidean distance to every K=4 centroid.
    distances = np.linalg.norm(
        kmeans.cluster_centers_ - new_scaled,
        axis=1,
    )

    print("\nScaled new subscriber:", np.round(new_scaled[0], 4))
    nearest_id = int(np.argmin(distances))
    predicted_id = int(kmeans.predict(new_scaled)[0])

    if nearest_id != predicted_id:
        raise AssertionError(
            "Nearest-centroid assignment disagrees with KMeans.predict."
        )

    distance_table = pd.DataFrame({
        "segment_id": np.arange(FINAL_K),
        "segment_name": [
            names[i] for i in range(FINAL_K)
        ],
        "euclidean_distance": distances,
    }).sort_values(
        "euclidean_distance"
    )

    print("\nNEW SUBSCRIBER EXAMPLE")
    print(new_subscriber.to_string(index=False))
    print("\nDistances to K=4 centroids:")
    print(distance_table.round(4).to_string(index=False))
    print(
        "\nAssigned segment:",
        names[predicted_id],
        "(segment_id:",
        predicted_id,
        ")",
    )

    # ---------------------------------------------------------
    # 7. CORRELATION / MULTICOLLINEARITY CHECK
    # ---------------------------------------------------------

    correlation_features = [
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
    ]

    correlations = df[
        correlation_features
    ].corr()

    print("\nVIEWING FEATURE CORRELATION MATRIX")
    print(correlations.round(3).to_string())

    print("\nCORRELATION PAIRS ABOVE 0.90")

    high_pairs = []

    for i in range(len(correlation_features)):
        for j in range(i + 1, len(correlation_features)):
            first = correlation_features[i]
            second = correlation_features[j]
            value = correlations.loc[first, second]

            if abs(value) > 0.90:
                high_pairs.append({
                    "feature_1": first,
                    "feature_2": second,
                    "correlation": float(value),
                })

    high_pairs_df = pd.DataFrame(high_pairs)

    if not high_pairs_df.empty:
        print(high_pairs_df.round(3).to_string(index=False))
    else:
        print("No pairs above 0.90.")

    correlations.to_csv(
        OUT / "viewing_feature_correlations.csv"
    )

    high_pairs_df.to_csv(
        OUT / "high_correlation_pairs.csv",
        index=False,
    )

    print("\nSAVED")
    print("outputs/segments.csv")
    print("outputs/segment_profiles.csv")
    print("outputs/cluster_evaluation.csv")
    print("\nPART C SEGMENTATION COMPLETED.")


if __name__ == "__main__":
    main()
