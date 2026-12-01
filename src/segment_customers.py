
"""Part C: K-means segmentation, cluster evaluation and stability."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    adjusted_rand_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "clean" / "churn_features.csv"
MODEL = ROOT / "outputs" / "churn_model.joblib"
OUT = ROOT / "outputs"

FINAL_K = 4
SEEDS = [10, 20, 30, 42, 50]


def make_ohe():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(numeric, categorical):
    return ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())
        ]), numeric),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", make_ohe())
        ]), categorical)
    ])


def main():
    if not FEATURES.exists() or not MODEL.exists():
        raise FileNotFoundError(
            "Complete Part B before running Part C."
        )

    OUT.mkdir(exist_ok=True)

    df = pd.read_csv(FEATURES)
    saved = joblib.load(MODEL)

    churn_pipe = saved["pipeline"]
    threshold = float(saved["threshold"])

    X = df.drop(
        columns=["churned", "subscriber_id"],
        errors="ignore"
    )

    probabilities = churn_pipe.predict_proba(X)[:, 1]

    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(
        include=["object", "category", "bool", "str"]
    ).columns.tolist()

    preprocess = build_preprocessor(numeric, categorical)
    matrix = preprocess.fit_transform(X)

    # Evaluate possible cluster counts.
    evaluation_rows = []

    for k in range(2, 9):
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=20
        )

        labels = model.fit_predict(matrix)

        evaluation_rows.append({
            "k": k,
            "inertia": float(model.inertia_),
            "silhouette_score": float(
                silhouette_score(matrix, labels)
            ),
            "davies_bouldin_score": float(
                davies_bouldin_score(matrix, labels)
            )
        })

    evaluation = pd.DataFrame(evaluation_rows)

    evaluation.to_csv(
        OUT / "cluster_evaluation.csv",
        index=False
    )

    # Stability: compare five initializations using ARI.
    reference_labels = None
    stability_rows = []

    for seed in SEEDS:
        model = KMeans(
            n_clusters=FINAL_K,
            random_state=seed,
            n_init=20
        )

        labels = model.fit_predict(matrix)

        if reference_labels is None:
            reference_labels = labels
            ari = 1.0
        else:
            ari = adjusted_rand_score(
                reference_labels,
                labels
            )

        stability_rows.append({
            "random_seed": seed,
            "adjusted_rand_index_vs_first_seed": float(ari),
            "inertia": float(model.inertia_)
        })

    stability = pd.DataFrame(stability_rows)

    stability.to_csv(
        OUT / "clustering_stability.csv",
        index=False
    )

    # Final model remains K=4.
    kmeans = KMeans(
        n_clusters=FINAL_K,
        random_state=42,
        n_init=20
    )

    cluster_ids = kmeans.fit_predict(matrix)

    result = df.copy()
    result["cluster_id"] = cluster_ids
    result["churn_probability"] = probabilities

    result["churn_risk_band"] = [
        "High" if p >= threshold
        else ("Medium" if p >= threshold * 0.65 else "Low")
        for p in probabilities
    ]

    # Build meaningful profiles.
    result["high_risk_flag"] = (
        result["churn_risk_band"] == "High"
    ).astype(int)

    profile = result.groupby("cluster_id").agg(
        subscribers=("subscriber_id", "count"),
        average_monthly_recharge_inr=(
            "monthly_recharge_inr", "mean"
        ),
        average_tenure_months=("tenure_months", "mean"),
        average_viewing_hours=("hours_watched_per_week", "mean"),
        average_churn_probability=("churn_probability", "mean"),
        average_failed_recharges=("failed_recharge_count", "mean"),
        high_risk_subscribers=("high_risk_flag", "sum")
    ).reset_index()

    # Name clusters from observed characteristics.
    at_risk_cluster = int(
        profile.sort_values(
            "average_churn_probability",
            ascending=False
        ).iloc[0]["cluster_id"]
    )

    remaining = profile[
        profile["cluster_id"] != at_risk_cluster
    ].copy()

    premium_cluster = int(
        remaining.sort_values(
            "average_monthly_recharge_inr",
            ascending=False
        ).iloc[0]["cluster_id"]
    )

    remaining = remaining[
        remaining["cluster_id"] != premium_cluster
    ]

    names = {
        at_risk_cluster: "At-Risk",
        premium_cluster: "Premium"
    }

    if len(remaining) >= 1:
        engaged_cluster = int(
            remaining.sort_values(
                "average_viewing_hours",
                ascending=False
            ).iloc[0]["cluster_id"]
        )
        names[engaged_cluster] = "Engaged"

    for cluster in profile["cluster_id"]:
        cluster = int(cluster)
        if cluster not in names:
            names[cluster] = "Value"

    result["segment"] = result["cluster_id"].map(names)
    profile["segment"] = profile["cluster_id"].map(names)

    result = result.drop(columns=["high_risk_flag"])

    # Save outputs.
    result.to_csv(
        OUT / "segments.csv",
        index=False
    )

    profile.to_csv(
        OUT / "segment_profiles.csv",
        index=False
    )

    joblib.dump({
        "preprocessor": preprocess,
        "kmeans": kmeans,
        "segment_names": names,
        "selected_k": FINAL_K
    }, OUT / "segmentation_model.joblib")

    print("\nCLUSTER EVALUATION")
    print(evaluation.to_string(index=False))

    print("\nCLUSTER STABILITY")
    print(stability.to_string(index=False))

    print("\nFINAL SEGMENT PROFILES")
    print(profile.to_string(index=False))

    print("\nSaved Part C segmentation outputs.")


if __name__ == "__main__":
    main()
