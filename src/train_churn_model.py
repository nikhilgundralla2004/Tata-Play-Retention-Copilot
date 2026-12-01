
"""Part B: leakage-aware churn modelling, tuning and evaluation."""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


ROOT = Path(__file__).resolve().parents[1]
FEATURES_FILE = ROOT / "data" / "clean" / "churn_features.csv"
SUBSCRIBERS_FILE = ROOT / "data" / "clean" / "subscribers.csv"
OUT = ROOT / "outputs"

SEED = 42
FALSE_NEGATIVE_COST = 1200
FALSE_POSITIVE_COST = 300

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


def make_ohe():
    """Create a compatible OneHotEncoder."""
    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )
    except TypeError:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=False,
        )


def build_preprocessor(numeric, categorical):
    """Build numeric and categorical preprocessing pipelines."""

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_ohe()),
    ])

    return ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical),
    ])


def build_pipeline(model, numeric, categorical):
    """Combine preprocessing and a classifier into one pipeline."""

    return Pipeline([
        ("preprocess", build_preprocessor(numeric, categorical)),
        ("model", model),
    ])


def business_cost(actual, predicted):
    """Calculate the business cost of false negatives and false positives."""

    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    return int(
        FALSE_NEGATIVE_COST * fn
        + FALSE_POSITIVE_COST * fp
    )


def metrics_at_threshold(actual, probabilities, threshold):
    """Calculate classification and business metrics at a threshold."""

    predicted = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(
            precision_score(actual, predicted, zero_division=0)
        ),
        "recall": float(
            recall_score(actual, predicted, zero_division=0)
        ),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "business_cost_inr": business_cost(actual, predicted),
    }


def select_validation_threshold(actual, probabilities):
    """Select the lowest-cost threshold using validation data only."""

    rows = []

    for threshold in np.arange(0.10, 0.901, 0.05):
        rows.append(
            metrics_at_threshold(
                actual,
                probabilities,
                round(float(threshold), 2),
            )
        )

    table = pd.DataFrame(rows)

    best = table.sort_values(
        ["business_cost_inr", "threshold"],
        ascending=[True, True],
    ).iloc[0]

    return float(best["threshold"]), table


def get_feature_names(pipeline):
    """Return names of transformed features."""

    preprocess = pipeline.named_steps["preprocess"]

    try:
        return preprocess.get_feature_names_out()
    except Exception:
        return np.array(
            [f"feature_{i}" for i in range(
                pipeline.named_steps["model"].n_features_in_
            )]
        )


def main():
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
    )

    if not FEATURES_FILE.exists() or not SUBSCRIBERS_FILE.exists():
        raise FileNotFoundError(
            "Run Part A and python src/feature_engineering.py first."
        )

    OUT.mkdir(exist_ok=True)

    df = pd.read_csv(FEATURES_FILE)
    subscribers = pd.read_csv(SUBSCRIBERS_FILE)

    # ---------------------------------------------------------
    # 1. VALIDATE THE FEATURE DATA
    # ---------------------------------------------------------

    expected_columns = (
        ["subscriber_id"]
        + NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
        + ["churned"]
    )

    if df.columns.tolist() != expected_columns:
        raise ValueError(
            "churn_features.csv does not have the expected columns.\n"
            f"Expected: {expected_columns}\n"
            f"Received: {df.columns.tolist()}"
        )

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = df["churned"].astype(int)
    subscriber_ids = df["subscriber_id"].astype(str)

    if not y.isin([0, 1]).all():
        raise ValueError("Target must contain only 0 and 1.")

    print("\nPART B: CHURN PREDICTION")
    print("Total subscribers:", len(df))
    print("Churned:", int(y.sum()))
    print("Churn rate:", round(y.mean() * 100, 2), "%")

    # ---------------------------------------------------------
    # 2. TRAIN / VALIDATION / TEST SPLIT
    # ---------------------------------------------------------

    all_indices = np.arange(len(df))

    train_val_idx, test_idx = train_test_split(
        all_indices,
        test_size=0.20,
        random_state=SEED,
        stratify=y,
    )

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=0.25,
        random_state=SEED,
        stratify=y.iloc[train_val_idx],
    )

    X_train = X.iloc[train_idx].copy()
    X_val = X.iloc[val_idx].copy()
    X_test = X.iloc[test_idx].copy()

    y_train = y.iloc[train_idx]
    y_val = y.iloc[val_idx]
    y_test = y.iloc[test_idx]

    print("\nDATA SPLIT")
    print("Training:", len(train_idx), "Churned:", int(y_train.sum()))
    print("Validation:", len(val_idx), "Churned:", int(y_val.sum()))
    print("Test:", len(test_idx), "Churned:", int(y_test.sum()))

    # ---------------------------------------------------------
    # 3. LEAKAGE EXPERIMENT
    # ---------------------------------------------------------

    print("\nLEAKAGE EXPERIMENT")

    leakage_columns = [
        "closure_request_logged",
        "next_cycle_recharge_inr",
    ]

    missing_leakage = (
        set(leakage_columns) - set(subscribers.columns)
    )

    if missing_leakage:
        raise ValueError(
            "The raw subscribers.csv is missing leakage experiment "
            f"columns: {sorted(missing_leakage)}"
        )

    leakage_data = subscribers[
        ["subscriber_id"] + leakage_columns
    ].copy()

    leakage_data["subscriber_id"] = (
        leakage_data["subscriber_id"].astype(str)
    )

    leakage_data["next_cycle_recharge_inr"] = pd.to_numeric(
        leakage_data["next_cycle_recharge_inr"],
        errors="coerce",
    )

    leakage_data["closure_request_logged"] = (
        leakage_data["closure_request_logged"]
        .fillna("Missing")
        .astype(str)
    )

    leakage_data = (
        df[["subscriber_id", "churned"]]
        .merge(leakage_data, on="subscriber_id", how="left")
    )

    leakage_X = leakage_data[
        leakage_columns
    ].copy()

    leakage_numeric = ["next_cycle_recharge_inr"]
    leakage_categorical = ["closure_request_logged"]

    # This comparison uses training and validation only.
    leakage_pipe = build_pipeline(
        RandomForestClassifier(
            n_estimators=100,
            random_state=SEED,
        ),
        leakage_numeric,
        leakage_categorical,
    )

    leakage_pipe.fit(
        leakage_X.iloc[train_idx],
        y_train,
    )

    leakage_pred = leakage_pipe.predict(
        leakage_X.iloc[val_idx]
    )

    leakage_f1 = f1_score(
        y_val,
        leakage_pred,
        zero_division=0,
    )

    clean_reference = build_pipeline(
        RandomForestClassifier(
            n_estimators=100,
            random_state=SEED,
        ),
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES,
    )

    clean_reference.fit(X_train, y_train)

    clean_reference_pred = clean_reference.predict(X_val)

    clean_reference_f1 = f1_score(
        y_val,
        clean_reference_pred,
        zero_division=0,
    )

    print(
        "With leakage columns - validation F1:",
        round(leakage_f1, 4),
    )
    print(
        "Without leakage columns - validation F1:",
        round(clean_reference_f1, 4),
    )

    print(
        "Leakage columns excluded from the final model:",
        leakage_columns,
    )

    # ---------------------------------------------------------
    # 4. BASELINE AND MODEL COMPARISONS
    # ---------------------------------------------------------

    print("\nBASELINE AND MODEL COMPARISON")

    majority_prediction = np.zeros(len(y_val), dtype=int)

    print(
        "Majority baseline:",
        {
            "accuracy": round(
                accuracy_score(y_val, majority_prediction), 4
            ),
            "f1": round(
                f1_score(
                    y_val,
                    majority_prediction,
                    zero_division=0,
                ),
                4,
            ),
        },
    )

    comparison_rows = []

    def compare_model(name, model):
        """Fit a model on training data and report validation metrics."""

        pipe = build_pipeline(
            model,
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES,
        )

        pipe.fit(X_train, y_train)

        train_pred = pipe.predict(X_train)
        val_pred = pipe.predict(X_val)

        row = {
            "model": name,
            "train_accuracy": accuracy_score(y_train, train_pred),
            "validation_accuracy": accuracy_score(y_val, val_pred),
            "validation_precision": precision_score(
                y_val, val_pred, zero_division=0
            ),
            "validation_recall": recall_score(
                y_val, val_pred, zero_division=0
            ),
            "validation_f1": f1_score(
                y_val, val_pred, zero_division=0
            ),
        }

        comparison_rows.append(row)

        print(name, {
            key: round(value, 4)
            for key, value in row.items()
            if key != "model"
        })

        return pipe

    compare_model(
        "LogisticRegression",
        LogisticRegression(max_iter=1000),
    )

    # Unrestricted decision tree.
    compare_model(
        "DecisionTree_unrestricted",
        DecisionTreeClassifier(random_state=SEED),
    )

    # Decision-tree depth experiment.
    print("\nDECISION TREE DEPTH EXPERIMENT")

    depth_rows = []

    for depth in range(1, 11):
        pipe = build_pipeline(
            DecisionTreeClassifier(
                max_depth=depth,
                random_state=SEED,
            ),
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES,
        )

        pipe.fit(X_train, y_train)

        train_pred = pipe.predict(X_train)
        val_pred = pipe.predict(X_val)

        depth_rows.append({
            "max_depth": depth,
            "train_accuracy": accuracy_score(y_train, train_pred),
            "validation_accuracy": accuracy_score(y_val, val_pred),
            "validation_f1": f1_score(
                y_val, val_pred, zero_division=0
            ),
        })

    depth_table = pd.DataFrame(depth_rows)

    print(depth_table.round(4).to_string(index=False))

    depth_table.to_csv(
        OUT / "decision_tree_depth_experiment.csv",
        index=False,
    )

    compare_model(
        "RandomForest_default",
        RandomForestClassifier(
            n_estimators=100,
            random_state=SEED,
        ),
    )

    pd.DataFrame(comparison_rows).to_csv(
        OUT / "model_comparison.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # 5. GRID SEARCH WITH TRAINING DATA ONLY
    # ---------------------------------------------------------

    print("\nGRID SEARCH - TRAINING DATA ONLY")

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    lr_pipeline = build_pipeline(
        LogisticRegression(max_iter=1000),
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES,
    )

    lr_grid = {
        "model__C": [0.01, 0.1, 1, 10, 100],
    }

    lr_search = GridSearchCV(
        lr_pipeline,
        param_grid=lr_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        return_train_score=True,
    )

    lr_search.fit(X_train, y_train)

    rf_pipeline = build_pipeline(
        RandomForestClassifier(random_state=SEED),
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES,
    )

    rf_grid = {
        "model__n_estimators": [50, 100, 150],
        "model__max_depth": [3, 4, 5, 6, 8],
        "model__max_features": [3, 4, 5],
    }

    rf_search = GridSearchCV(
        rf_pipeline,
        param_grid=rf_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        return_train_score=True,
    )

    rf_search.fit(X_train, y_train)

    search_results = []

    for name, search in [
        ("LogisticRegression", lr_search),
        ("RandomForest", rf_search),
    ]:
        best_index = search.best_index_

        row = {
            "model": name,
            "best_parameters": json.dumps(
                search.best_params_,
                default=str,
            ),
            "mean_cv_f1": float(search.best_score_),
            "std_cv_f1": float(
                search.cv_results_["std_test_score"][best_index]
            ),
        }

        search_results.append(row)
        print(row)

    pd.DataFrame(search_results).to_csv(
        OUT / "grid_search_results.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # 6. SELECT THRESHOLDS USING VALIDATION DATA ONLY
    # ---------------------------------------------------------

    print("\nVALIDATION THRESHOLD SELECTION")

    tuned_models = {
        "LogisticRegression": lr_search.best_estimator_,
        "RandomForest": rf_search.best_estimator_,
    }

    validation_results = {}
    threshold_tables = []

    for name, pipeline in tuned_models.items():
        probabilities = pipeline.predict_proba(X_val)[:, 1]

        threshold, table = select_validation_threshold(
            y_val,
            probabilities,
        )

        table.insert(0, "model", name)
        threshold_tables.append(table)

        selected_metrics = metrics_at_threshold(
            y_val,
            probabilities,
            threshold,
        )

        validation_results[name] = {
            "pipeline": pipeline,
            "threshold": threshold,
            "metrics": selected_metrics,
        }

        print(name, selected_metrics)

    pd.concat(
        threshold_tables,
        ignore_index=True,
    ).to_csv(
        OUT / "validation_threshold_analysis.csv",
        index=False,
    )

    # Select the model by validation business cost.
    selected_name = min(
        validation_results,
        key=lambda name: validation_results[name][
            "metrics"
        ]["business_cost_inr"],
    )

    selected_pipeline = validation_results[
        selected_name
    ]["pipeline"]

    selected_threshold = validation_results[
        selected_name
    ]["threshold"]

    print("\nSELECTED MODEL:", selected_name)
    print("SELECTED THRESHOLD:", selected_threshold)
    print(
        "VALIDATION BUSINESS COST:",
        validation_results[selected_name]["metrics"][
            "business_cost_inr"
        ],
    )

    # ---------------------------------------------------------
    # 7. FINAL TEST EVALUATION - RUN ONLY ONCE
    # ---------------------------------------------------------

    print("\nFINAL TEST EVALUATION")

    test_probabilities = selected_pipeline.predict_proba(
        X_test
    )[:, 1]

    test_metrics = metrics_at_threshold(
        y_test,
        test_probabilities,
        selected_threshold,
    )

    print("Selected model:", selected_name)
    print("Test metrics:", test_metrics)

    no_action_cost = int(
        FALSE_NEGATIVE_COST * y_test.sum()
    )

    offer_all_cost = int(
        FALSE_POSITIVE_COST * (len(y_test) - y_test.sum())
    )

    print("No-action test cost:", no_action_cost)
    print("Offer-all test cost:", offer_all_cost)

    # ---------------------------------------------------------
    # 8. FEATURE IMPORTANCE
    # ---------------------------------------------------------

    print("\nFEATURE IMPORTANCE")

    transformed_names = get_feature_names(selected_pipeline)
    model = selected_pipeline.named_steps["model"]

    importance_rows = []

    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_

        for name, value in zip(transformed_names, values):
            importance_rows.append({
                "feature": name,
                "importance": float(value),
            })

        importance_table = pd.DataFrame(
            importance_rows
        ).sort_values(
            "importance",
            ascending=False,
        )

        print("\nRandom Forest feature importance:")
        print(importance_table.head(15).to_string(index=False))

        importance_table.to_csv(
            OUT / "feature_importance.csv",
            index=False,
        )

    elif hasattr(model, "coef_"):
        values = model.coef_[0]

        for name, value in zip(transformed_names, values):
            importance_rows.append({
                "feature": name,
                "coefficient": float(value),
            })

        coefficient_table = pd.DataFrame(
            importance_rows
        ).sort_values(
            "coefficient",
            key=lambda column: column.abs(),
            ascending=False,
        )

        print("\nLogistic Regression coefficients:")
        print(coefficient_table.head(15).to_string(index=False))

        coefficient_table.to_csv(
            OUT / "feature_coefficients.csv",
            index=False,
        )

    # ---------------------------------------------------------
    # 9. SAVE MODEL AND TEST SCORES
    # ---------------------------------------------------------

    model_path = OUT / "churn_model.joblib"

    joblib.dump(
        {
            "pipeline": selected_pipeline,
            "threshold": selected_threshold,
            "selected_model": selected_name,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "false_negative_cost": FALSE_NEGATIVE_COST,
            "false_positive_cost": FALSE_POSITIVE_COST,
        },
        model_path,
    )

    # Verify that the saved pipeline reproduces test probabilities.
    loaded = joblib.load(model_path)

    reloaded_probabilities = loaded["pipeline"].predict_proba(
        X_test
    )[:, 1]

    if not np.allclose(
        test_probabilities,
        reloaded_probabilities,
        atol=1e-12,
    ):
        raise AssertionError(
            "Reloaded model predictions do not match."
        )

    print("Reloaded model predictions verified.")

    test_scores = pd.DataFrame({
        "subscriber_id": subscriber_ids.iloc[test_idx].values,
        "churn_probability": test_probabilities,
        "churned": y_test.values,
    })

    test_scores.to_csv(
        OUT / "test_scores.csv",
        index=False,
    )

    summary = {
        "selected_model": selected_name,
        "selected_threshold": selected_threshold,
        "false_negative_cost_inr": FALSE_NEGATIVE_COST,
        "false_positive_cost_inr": FALSE_POSITIVE_COST,
        "training_rows": len(train_idx),
        "validation_rows": len(val_idx),
        "test_rows": len(test_idx),
        "validation_metrics": validation_results[
            selected_name
        ]["metrics"],
        "test_metrics": test_metrics,
        "no_action_test_cost_inr": no_action_cost,
        "offer_all_test_cost_inr": offer_all_cost,
        "test_probabilities_reload_verified": True,
    }

    (OUT / "churn_metrics.json").write_text(
        json.dumps(summary, indent=2, default=str),
        encoding="utf-8",
    )

    print("\nSAVED OUTPUTS")
    print("Model:", model_path.relative_to(ROOT))
    print("Test scores:", "outputs/test_scores.csv")
    print("Metrics:", "outputs/churn_metrics.json")
    print("\nPART B MODEL TRAINING COMPLETED.")


if __name__ == "__main__":
    main()
