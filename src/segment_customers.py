"""Part C, Tasks 1-3: K-means subscriber segmentation and profiling."""
from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "clean" / "churn_features.csv"
MODEL = ROOT / "outputs" / "churn_model.joblib"
OUT = ROOT / "outputs"


def make_ohe():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def main():
    if not FEATURES.exists() or not MODEL.exists():
        raise FileNotFoundError("Complete Part B before running Part C.")

    df = pd.read_csv(FEATURES)
    saved = joblib.load(MODEL)
    churn_pipe = saved["pipeline"]
    threshold = float(saved["threshold"])

    X = df.drop(columns=["churned", "subscriber_id"], errors="ignore")
    probabilities = churn_pipe.predict_proba(X)[:, 1]

    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    preprocess = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())
        ]), numeric),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", make_ohe())
        ]), categorical)
    ])

    matrix = preprocess.fit_transform(X)
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=20)
    cluster_ids = kmeans.fit_predict(matrix)

    result = df.copy()
    result["cluster_id"] = cluster_ids
    result["churn_probability"] = probabilities
    result["churn_risk_band"] = [
        "High" if p >= threshold else ("Medium" if p >= threshold * 0.65 else "Low")
        for p in probabilities
    ]

    profile = result.groupby("cluster_id").agg(
        subscribers=("subscriber_id", "count"),
        average_monthly_recharge_inr=("monthly_recharge_inr", "mean"),
        average_tenure_months=("tenure_months", "mean"),
        average_churn_probability=("churn_probability", "mean"),
        high_risk_subscribers=("churn_risk_band", lambda s: int((s == "High").sum()))
    ).reset_index()

    # Assign descriptive names from observed cluster profiles, not arbitrary IDs.
    at_risk_cluster = int(profile.sort_values(
        "average_churn_probability", ascending=False
    ).iloc[0]["cluster_id"])
    remaining = profile.loc[profile["cluster_id"] != at_risk_cluster]
    premium_cluster = int(remaining.sort_values(
        "average_monthly_recharge_inr", ascending=False
    ).iloc[0]["cluster_id"])
    other_clusters = [
        int(c) for c in profile["cluster_id"]
        if int(c) not in {at_risk_cluster, premium_cluster}
    ]
    other_clusters = sorted(
        other_clusters,
        key=lambda c: float(profile.loc[
            profile["cluster_id"] == c, "average_monthly_recharge_inr"
        ].iloc[0]),
        reverse=True
    )
    names = {at_risk_cluster: "At-Risk", premium_cluster: "Premium"}
    if other_clusters:
        names[other_clusters[0]] = "Engaged"
    if len(other_clusters) > 1:
        names[other_clusters[1]] = "Value"

    result["segment"] = result["cluster_id"].map(names)
    profile["segment"] = profile["cluster_id"].map(names)
    OUT.mkdir(exist_ok=True)
    result.to_csv(OUT / "segments.csv", index=False)
    profile.to_csv(OUT / "segment_profiles.csv", index=False)
    joblib.dump({
        "preprocessor": preprocess,
        "kmeans": kmeans,
        "segment_names": names
    }, OUT / "segmentation_model.joblib")

    print("Saved outputs/segments.csv and outputs/segment_profiles.csv")
    print(profile.to_string(index=False))


if __name__ == "__main__":
    main()
