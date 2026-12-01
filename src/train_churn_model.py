
"""Part B: tuned churn prediction with business-cost threshold selection."""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    RandomizedSearchCV,
    cross_val_predict
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "clean" / "churn_features.csv"
OUT = ROOT / "outputs"

SEED = 42

# Illustrative business assumptions. Replace with assignment costs if provided.
FALSE_NEGATIVE_COST = 500.0
FALSE_POSITIVE_COST = 50.0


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


def choose_cost_threshold(y_true, probabilities):
    """Choose threshold with minimum business cost."""
    candidates = np.arange(0.05, 0.96, 0.01)
    rows = []

    for threshold in candidates:
        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).ravel()

        total_cost = (
            fn * FALSE_NEGATIVE_COST
            + fp * FALSE_POSITIVE_COST
        )

        rows.append({
            "threshold": float(threshold),
            "false_negatives": int(fn),
            "false_positives": int(fp),
            "true_positives": int(tp),
            "true_negatives": int(tn),
            "business_cost_inr": float(total_cost)
        })

    result = pd.DataFrame(rows).sort_values(
        ["business_cost_inr", "threshold"],
        ascending=[True, False]
    )

    return float(result.iloc[0]["threshold"]), result


def main():
    if not INPUT.exists():
        raise FileNotFoundError(
            "Run python src/feature_engineering.py first."
        )

    OUT.mkdir(exist_ok=True)

    df = pd.read_csv(INPUT)

    y = df["churned"].astype(int)
    X = df.drop(
        columns=["churned", "subscriber_id"],
        errors="ignore"
    )

    if y.nunique() != 2 or y.value_counts().min() < 5:
        raise ValueError(
            "Need both churn classes and at least five rows per class."
        )

    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(
        include=["object", "category", "bool", "str"]
    ).columns.tolist()

    prep = build_preprocessor(numeric, categorical)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=SEED,
        stratify=y
    )

    folds = min(5, int(y_train.value_counts().min()))

    cv = StratifiedKFold(
        n_splits=folds,
        shuffle=True,
        random_state=SEED
    )

    model_spaces = {
        "LogisticRegression": (
            LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=SEED
            ),
            {
                "model__C": [0.01, 0.1, 1.0, 10.0, 100.0]
            }
        ),
        "RandomForest": (
            RandomForestClassifier(
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1
            ),
            {
                "model__n_estimators": [200, 300, 500],
                "model__max_depth": [None, 5, 10, 20],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", 0.8]
            }
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(
                random_state=SEED
            ),
            {
                "model__max_iter": [100, 150, 250],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__max_leaf_nodes": [7, 15, 31],
                "model__l2_regularization": [0.0, 0.1, 1.0]
            }
        )
    }

    searches = {}
    comparison = []

    print("\nPART B: MODEL TUNING")

    for name, (model, parameters) in model_spaces.items():
        pipeline = Pipeline([
            ("preprocess", prep),
            ("model", model)
        ])

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=parameters,
            n_iter=10,
            scoring="roc_auc",
            cv=cv,
            random_state=SEED,
            n_jobs=-1,
            refit=True
        )

        search.fit(X_train, y_train)
        searches[name] = search

        comparison.append({
            "model": name,
            "best_cv_roc_auc": float(search.best_score_),
            "best_parameters": json.dumps(search.best_params_)
        })

        print(
            f"{name}: CV ROC-AUC = {search.best_score_:.4f}"
        )

    comparison_df = pd.DataFrame(comparison).sort_values(
        "best_cv_roc_auc",
        ascending=False
    )

    best_name = comparison_df.iloc[0]["model"]
    best_search = searches[best_name]
    best_pipe = best_search.best_estimator_

# Generate out-of-fold predictions using the selected model family.
# Hyperparameters are re-tuned within each fold; the model family
# was selected earlier using cross-validation on the training set.
    print("\nSelecting business-cost threshold...")

    oof_probabilities = cross_val_predict(
        best_search,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1
    )[:, 1]

    threshold, threshold_results = choose_cost_threshold(
        y_train.to_numpy(),
        oof_probabilities
    )

    threshold_results.to_csv(
        OUT / "churn_threshold_analysis.csv",
        index=False
    )

    # Evaluate once on untouched test data.
    probabilities = best_pipe.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    test_business_cost = (
        fn * FALSE_NEGATIVE_COST
        + fp * FALSE_POSITIVE_COST
    )

    metrics = {
        "selected_model": best_name,
        "best_parameters": best_search.best_params_,
        "decision_threshold": threshold,
        "false_negative_cost_assumption_inr": FALSE_NEGATIVE_COST,
        "false_positive_cost_assumption_inr": FALSE_POSITIVE_COST,
        "test_rows": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_test, predictions, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(
            average_precision_score(y_test, probabilities)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, predictions)
        ),
        "brier_score": float(
            brier_score_loss(y_test, probabilities)
        ),
        "test_business_cost_inr": float(test_business_cost),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "classification_report": classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0
        )
    }

    # Calibration curve data.
    fraction_positive, mean_predicted = calibration_curve(
        y_test,
        probabilities,
        n_bins=10,
        strategy="uniform"
    )

    pd.DataFrame({
        "mean_predicted_probability": mean_predicted,
        "fraction_of_positives": fraction_positive
    }).to_csv(
        OUT / "churn_calibration.csv",
        index=False
    )

    # Permutation importance on untouched test features.
    importance = permutation_importance(
        best_pipe,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=SEED,
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": importance.importances_mean,
        "importance_std": importance.importances_std
    }).sort_values(
        "importance_mean",
        ascending=False
    )

    importance_df.to_csv(
        OUT / "churn_feature_importance.csv",
        index=False
    )

    # Save model and artifacts.
    joblib.dump({
        "pipeline": best_pipe,
        "threshold": threshold,
        "feature_columns": X.columns.tolist(),
        "selected_model": best_name,
        "false_negative_cost": FALSE_NEGATIVE_COST,
        "false_positive_cost": FALSE_POSITIVE_COST
    }, OUT / "churn_model.joblib")

    pd.DataFrame({
        "subscriber_id": df.loc[X_test.index, "subscriber_id"].values,
        "actual_churned": y_test.to_numpy(),
        "churn_probability": probabilities,
        "predicted_churned": predictions
    }).to_csv(
        OUT / "test_scores.csv",
        index=False
    )

    comparison_df.to_csv(
        OUT / "churn_model_comparison.csv",
        index=False
    )

    (OUT / "churn_metrics.json").write_text(
        json.dumps(metrics, indent=2, default=str),
        encoding="utf-8"
    )

    print("\nPART B RESULTS")
    print("Selected model:", best_name)
    print("Decision threshold:", round(threshold, 3))

    for key in [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "pr_auc",
        "balanced_accuracy",
        "brier_score"
    ]:
        print(f"{key}: {metrics[key]:.4f}")

    print("Test business cost:", test_business_cost)
    print("Saved Part B outputs.")


if __name__ == "__main__":
    main()
