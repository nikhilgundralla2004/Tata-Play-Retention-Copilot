"""Part B, Tasks 2-7: train, compare, threshold, evaluate and save churn model."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "clean" / "churn_features.csv"
OUT = ROOT / "outputs"
SEED = 42


def make_ohe():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def choose_threshold(y, probabilities):
    candidates = np.arange(0.10, 0.91, 0.01)
    scores = [
        (f1_score(y, probabilities >= t, zero_division=0), t)
        for t in candidates
    ]
    return float(max(scores, key=lambda x: (x[0], x[1]))[1])


def main():
    if not INPUT.exists():
        raise FileNotFoundError("Run python src/feature_engineering.py first.")

    df = pd.read_csv(INPUT)
    y = df["churned"].astype(int)
    X = df.drop(columns=["churned", "subscriber_id"], errors="ignore")
    if y.nunique() != 2 or y.value_counts().min() < 5:
        raise ValueError("Need both churn classes and at least five rows per class.")

    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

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
        "LogisticRegression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=SEED
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced",
            random_state=SEED, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.08, random_state=SEED
        )
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    folds = min(5, int(y_train.value_counts().min()))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)

    pipelines = {}
    comparison = []
    for name, model in models.items():
        pipe = Pipeline([("preprocess", prep), ("model", model)])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipelines[name] = pipe
        comparison.append({
            "model": name,
            "cv_roc_auc_mean": float(cv_scores.mean()),
            "cv_roc_auc_std": float(cv_scores.std())
        })
        print(f"{name}: CV ROC-AUC {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

    comparison_df = pd.DataFrame(comparison).sort_values(
        "cv_roc_auc_mean", ascending=False
    )
    best_name = comparison_df.iloc[0]["model"]
    best_pipe = pipelines[best_name]

    # Threshold is selected from out-of-fold TRAIN predictions, not test labels.
    oof = cross_val_predict(best_pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold = choose_threshold(y_train.to_numpy(), oof)

    best_pipe.fit(X_train, y_train)
    probabilities = best_pipe.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "selected_model": best_name,
        "decision_threshold": threshold,
        "test_rows": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        )
    }

    OUT.mkdir(exist_ok=True)
    joblib.dump({
        "pipeline": best_pipe,
        "threshold": threshold,
        "feature_columns": X.columns.tolist(),
        "selected_model": best_name
    }, OUT / "churn_model.joblib")

    pd.DataFrame({
        "subscriber_id": df.loc[X_test.index, "subscriber_id"].values,
        "actual_churned": y_test.to_numpy(),
        "churn_probability": probabilities,
        "predicted_churned": predictions
    }).to_csv(OUT / "test_scores.csv", index=False)
    comparison_df.to_csv(OUT / "churn_model_comparison.csv", index=False)
    (OUT / "churn_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\nSelected:", best_name, "| threshold:", round(threshold, 2))
    for key in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
        print(f"{key}: {metrics[key]:.4f}")
    print("Saved model and test predictions in outputs/.")


if __name__ == "__main__":
    main()
