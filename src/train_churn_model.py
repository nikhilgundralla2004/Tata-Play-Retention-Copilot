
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
    # 3. LEAKAGE EXPERIMENT (all features, with and without the leaks)
    # ---------------------------------------------------------

    print("\nLEAKAGE EXPERIMENT")

    leak_numeric = ["next_cycle_recharge_inr"]
    leak_categorical = ["closure_request_logged"]
    leaked = df.merge(
        subscribers[["subscriber_id"] + leak_numeric + leak_categorical],
        on="subscriber_id",
        how="left",
    )

    leakage_results = {}
    for label, numeric, categorical in [
        ("with_leakage", NUMERIC_FEATURES + leak_numeric,
         CATEGORICAL_FEATURES + leak_categorical),
        ("without_leakage", NUMERIC_FEATURES, CATEGORICAL_FEATURES),
    ]:
        pipe = build_pipeline(
            RandomForestClassifier(n_estimators=100, random_state=SEED),
            numeric,
            categorical,
        )
        pipe.fit(leaked.iloc[train_idx][numeric + categorical], y_train)
        pred = pipe.predict(leaked.iloc[val_idx][numeric + categorical])
        leakage_results[label] = {
            "accuracy": float(accuracy_score(y_val, pred)),
            "f1": float(f1_score(y_val, pred)),
        }
        print(label, leakage_results[label])

    # ---------------------------------------------------------
    # PREPROCESSOR CHECK (fitted on training rows only)
    # ---------------------------------------------------------

    preprocessor = build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    transformed = preprocessor.fit_transform(X_train)
    numeric_steps = preprocessor.named_transformers_["num"]
    age_position = NUMERIC_FEATURES.index("age")
    tenure_position = NUMERIC_FEATURES.index("tenure_months")
    assert not np.isnan(transformed).any()

    preprocessing = {
        "output_columns": int(transformed.shape[1]),
        "median_age": float(numeric_steps.named_steps["imputer"].statistics_[age_position]),
        "scaler_mean_tenure": float(numeric_steps.named_steps["scaler"].mean_[tenure_position]),
        "full_data_mean_tenure": float(X["tenure_months"].mean()),
        "missing_after_transform": int(np.isnan(transformed).sum()),
    }
    print("\nPREPROCESSING", preprocessing)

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

    n_combinations = len(rf_search.cv_results_["params"])
    print("Random forest combinations:", n_combinations,
          "model fits:", n_combinations * cv.get_n_splits())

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
    # 8. EXPLAIN BOTH TUNED MODELS
    # ---------------------------------------------------------

    rf_best = rf_search.best_estimator_
    importance = pd.DataFrame({
        "feature": get_feature_names(rf_best),
        "importance": rf_best.named_steps["model"].feature_importances_,
    }).sort_values("importance", ascending=False)
    importance.to_csv(OUT / "feature_importance.csv", index=False)
    print("\nRANDOM FOREST TOP FEATURES")
    print(importance.head(5).to_string(index=False))

    lr_best = lr_search.best_estimator_
    coefficients = pd.DataFrame({
        "feature": get_feature_names(lr_best),
        "coefficient": lr_best.named_steps["model"].coef_[0],
    })
    coefficients.to_csv(OUT / "feature_coefficients.csv", index=False)
    print("\nLOGISTIC REGRESSION COEFFICIENTS")
    print(coefficients.to_string(index=False))

    # Test results of both tuned models at their validation thresholds
    both_on_test = {}
    for name, result in validation_results.items():
        both_on_test[name] = metrics_at_threshold(
            y_test,
            result["pipeline"].predict_proba(X_test)[:, 1],
            result["threshold"],
        )
        print("TEST", name, both_on_test[name])

    # ---------------------------------------------------------
    # 9. SAVE MODEL AND TEST SCORES
    # ---------------------------------------------------------

    model_path = OUT / "churn_model.joblib"
    joblib.dump(selected_pipeline, model_path)
    reloaded = joblib.load(model_path)

    if not np.array_equal(
        selected_pipeline.predict(X_test), reloaded.predict(X_test)
    ) or not np.allclose(
        test_probabilities, reloaded.predict_proba(X_test)[:, 1], rtol=0, atol=1e-12
    ):
        raise AssertionError("Reloaded model predictions do not match.")

    print("Reloaded model reproduces the test predictions.")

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
        "preprocessing": preprocessing,
        "leakage_experiment": leakage_results,
        "grid_search": search_results,
        "validation_by_model": {
            k: v["metrics"] for k, v in validation_results.items()
        },
        "test_by_model": both_on_test,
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
