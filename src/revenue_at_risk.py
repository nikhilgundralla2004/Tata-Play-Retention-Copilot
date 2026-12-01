"""Part C, Tasks 4-6: compare recharge regressors and calculate revenue at risk."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SUBS = ROOT / "data" / "clean" / "subscribers.csv"
FEATURES = ROOT / "data" / "clean" / "churn_features.csv"
SEGMENTS = ROOT / "outputs" / "segments.csv"
CHURN_MODEL = ROOT / "outputs" / "churn_model.joblib"
OUT = ROOT / "outputs"


def make_ohe():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def main():
    for path in [SUBS, FEATURES, SEGMENTS, CHURN_MODEL]:
        if not path.exists():
            raise FileNotFoundError(f"Missing {path.relative_to(ROOT)}. Complete earlier tasks first.")

    subscribers = pd.read_csv(SUBS)
    features = pd.read_csv(FEATURES)
    segments = pd.read_csv(SEGMENTS)

    # next_cycle_recharge_inr is the regression target, never a predictor.
    target_map = subscribers.set_index("subscriber_id")["next_cycle_recharge_inr"]
    target = pd.to_numeric(features["subscriber_id"].map(target_map), errors="coerce")
    churned = features["churned"].astype(int)

    X = features.drop(columns=["subscriber_id", "churned"], errors="ignore")
    train_mask = (churned == 0) & target.notna()
    X_train_all = X.loc[train_mask]
    y_train_all = target.loc[train_mask]

    if len(X_train_all) < 30:
        raise ValueError("Not enough non-churned rows with a next-cycle recharge target.")

    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(include=["str", "object", "category", "bool"]).columns.tolist()

    # Multicollinearity diagnostic: calculate VIF on median-imputed, standardized
    # numeric predictors. Pseudoinverse keeps the calculation stable if columns
    # are perfectly or nearly linearly dependent.
    if numeric:
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        numeric_matrix = SimpleImputer(strategy="median").fit_transform(X[numeric])
        numeric_matrix = StandardScaler().fit_transform(numeric_matrix)
        design = np.column_stack([np.ones(len(numeric_matrix)), numeric_matrix])
        inverse = np.linalg.pinv(design.T @ design)
        vif_rows = []
        for index, column in enumerate(numeric, start=1):
            vif = float(inverse[index, index] * (design.T @ design)[index, index])
            vif_rows.append({"feature": column, "vif": vif})
        pd.DataFrame(vif_rows).sort_values("vif", ascending=False).to_csv(
            OUT / "revenue_feature_vif.csv", index=False
        )

    prep = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())
        ]), numeric),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", make_ohe())
        ]), categorical)
    ])

    models = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.01, max_iter=10000)
    }

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_train_all, y_train_all, test_size=0.20, random_state=42
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    comparison = []
    pipes = {}
    for name, model in models.items():
        pipe = Pipeline([("preprocess", prep), ("model", model)])
        mae_scores = -cross_val_score(
            pipe, X_tr, y_tr, cv=cv, scoring="neg_mean_absolute_error"
        )
        comparison.append({
            "model": name,
            "cv_mae_mean_inr": float(mae_scores.mean()),
            "cv_mae_std_inr": float(mae_scores.std())
        })
        pipes[name] = pipe

    comparison_df = pd.DataFrame(comparison).sort_values("cv_mae_mean_inr")
    best_name = comparison_df.iloc[0]["model"]
    best_pipe = pipes[best_name]
    best_pipe.fit(X_tr, y_tr)
    validation_predictions = best_pipe.predict(X_te)
    metrics = {
        "selected_model": best_name,
        "mae_inr": float(mean_absolute_error(y_te, validation_predictions)),
        "rmse_inr": float(np.sqrt(mean_squared_error(y_te, validation_predictions))),
        "r2": float(r2_score(y_te, validation_predictions)),
        "training_rows": int(len(X_tr)),
        "validation_rows": int(len(X_te))
    }

    # Refit selected model on all eligible non-churned examples for scoring all subscribers.
    best_pipe.fit(X_train_all, y_train_all)
    predicted_recharge = np.maximum(best_pipe.predict(X), 0)

    churn_bundle = joblib.load(CHURN_MODEL)
    churn_pipe = churn_bundle["pipeline"]
    churn_threshold = float(churn_bundle["threshold"])
    churn_X = features.drop(columns=["subscriber_id", "churned"], errors="ignore")
    churn_probability = churn_pipe.predict_proba(churn_X)[:, 1]

    scored = segments[["subscriber_id", "segment", "cluster_id"]].copy()
    scored["churn_probability"] = churn_probability
    scored["predicted_next_cycle_recharge_inr"] = predicted_recharge
    scored["revenue_at_risk_inr"] = churn_probability * predicted_recharge
    scored["risk_band"] = [
        "High" if p >= churn_threshold else ("Medium" if p >= churn_threshold * 0.65 else "Low")
        for p in churn_probability
    ]

    # Add tenure and failed recharge count for policy-based retention briefs.
    failed = pd.read_csv(ROOT / "data" / "clean" / "recharges.csv")
    failed["recharge_date"] = pd.to_datetime(failed["recharge_date"], errors="coerce")
    failed["status"] = failed["status"].astype(str).str.lower()
    six_months = failed.loc[
        (failed["recharge_date"] >= pd.Timestamp("2025-10-01"))
        & (failed["recharge_date"] <= pd.Timestamp("2026-03-31"))
        & (failed["status"] == "failed")
    ].groupby("subscriber_id").size()
    tenure = subscribers.set_index("subscriber_id")["tenure_months"]
    scored["tenure_months"] = scored["subscriber_id"].map(tenure)
    scored["failed_recharges_6m"] = scored["subscriber_id"].map(six_months).fillna(0).astype(int)

    scored = scored.sort_values("revenue_at_risk_inr", ascending=False)
    scored["retention_rank"] = range(1, len(scored) + 1)
    OUT.mkdir(exist_ok=True)
    scored.to_csv(OUT / "retention_priority.csv", index=False)
    comparison_df.to_csv(OUT / "revenue_model_comparison.csv", index=False)
    (OUT / "revenue_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    joblib.dump(best_pipe, OUT / "revenue_model.joblib")

    scored.head(15).to_csv(OUT / "top_15_retention_priority.csv", index=False)
    print("Revenue model:", best_name)
    print("Validation:", metrics)
    print("Saved outputs/retention_priority.csv and outputs/top_15_retention_priority.csv")


if __name__ == "__main__":
    main()
