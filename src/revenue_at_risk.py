
"""Part C: tune revenue models and calculate subscriber revenue at risk."""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import (
    KFold,
    GridSearchCV,
    cross_val_score,
    train_test_split
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]

SUBS = ROOT / "data" / "clean" / "subscribers.csv"
FEATURES = ROOT / "data" / "clean" / "churn_features.csv"
SEGMENTS = ROOT / "outputs" / "segments.csv"
CHURN_MODEL = ROOT / "outputs" / "churn_model.joblib"
OUT = ROOT / "outputs"

SEED = 42


def make_ohe():
    """Create a version-compatible OneHotEncoder."""
    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )
    except TypeError:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=False
        )


def build_preprocessor(numeric, categorical):
    """Build preprocessing pipelines for numeric and categorical features."""

    return ColumnTransformer([
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler())
            ]),
            numeric
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", make_ohe())
            ]),
            categorical
        )
    ])


def calculate_metrics(actual, predicted):
    """Calculate regression evaluation metrics."""

    return {
        "mae_inr": float(
            mean_absolute_error(actual, predicted)
        ),
        "rmse_inr": float(
            np.sqrt(mean_squared_error(actual, predicted))
        ),
        "r2": float(
            r2_score(actual, predicted)
        )
    }


def calculate_vif(X, numeric):
    """Calculate VIF for numeric predictors."""

    if not numeric:
        return

    numeric_matrix = SimpleImputer(
        strategy="median"
    ).fit_transform(X[numeric])

    numeric_matrix = StandardScaler().fit_transform(
        numeric_matrix
    )

    design = np.column_stack([
        np.ones(len(numeric_matrix)),
        numeric_matrix
    ])

    gram = design.T @ design
    inverse = np.linalg.pinv(gram)

    vif_rows = []

    for index, column in enumerate(numeric, start=1):
        vif = float(
            inverse[index, index] * gram[index, index]
        )

        vif_rows.append({
            "feature": column,
            "vif": vif
        })

    pd.DataFrame(vif_rows).sort_values(
        "vif",
        ascending=False
    ).to_csv(
        OUT / "revenue_feature_vif.csv",
        index=False
    )


def assign_retention_action(row, high_revenue_cutoff):
    """Assign a retention action based on churn risk and revenue risk."""

    if (
        row["risk_band"] == "High"
        and row["revenue_at_risk_inr"] >= high_revenue_cutoff
    ):
        return "Priority retention call"

    if (
        row["risk_band"] == "High"
        and row["failed_recharges_6m"] > 0
    ):
        return "Recharge assistance"

    if row["risk_band"] == "High":
        return "Automated retention message"

    if row["risk_band"] == "Medium":
        return "Proactive engagement"

    return "Loyalty engagement"


def main():

    OUT.mkdir(exist_ok=True)

    # ---------------------------------------------------------
    # STEP 1: LOAD INPUT DATA
    # ---------------------------------------------------------

    for path in [SUBS, FEATURES, SEGMENTS, CHURN_MODEL]:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path.relative_to(ROOT)}. "
                "Complete earlier tasks first."
            )

    subscribers = pd.read_csv(SUBS)
    features = pd.read_csv(FEATURES)
    segments = pd.read_csv(SEGMENTS)

    # ---------------------------------------------------------
    # STEP 2: PREPARE REGRESSION TARGET
    # ---------------------------------------------------------

    # Target is mapped separately and never enters the predictors.

    target_map = subscribers.set_index(
        "subscriber_id"
    )["next_cycle_recharge_inr"]

    target = pd.to_numeric(
        features["subscriber_id"].map(target_map),
        errors="coerce"
    )

    churned = features["churned"].astype(int)

    X = features.drop(
        columns=["subscriber_id", "churned"],
        errors="ignore"
    )

    # Train only on non-churned subscribers with known targets.

    train_mask = (churned == 0) & target.notna()

    X_train_all = X.loc[train_mask]
    y_train_all = target.loc[train_mask]

    if len(X_train_all) < 30:
        raise ValueError(
            "Not enough non-churned rows with next-cycle recharge."
        )

    # ---------------------------------------------------------
    # STEP 3: IDENTIFY FEATURE TYPES
    # ---------------------------------------------------------

    numeric = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical = X.select_dtypes(
        include=["object", "category", "bool", "str"]
    ).columns.tolist()

    # ---------------------------------------------------------
    # STEP 4: MULTICOLLINEARITY DIAGNOSTIC
    # ---------------------------------------------------------

    # Descriptive diagnostic; not used for model selection.

    calculate_vif(X_train_all, numeric)

    # ---------------------------------------------------------
    # STEP 5: TRAIN-VALIDATION SPLIT
    # ---------------------------------------------------------

    prep = build_preprocessor(
        numeric,
        categorical
    )

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_train_all,
        y_train_all,
        test_size=0.20,
        random_state=SEED
    )

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
    )

    # ---------------------------------------------------------
    # STEP 6: REGRESSION MODEL TUNING
    # ---------------------------------------------------------

    model_spaces = {
        "LinearRegression": (
            LinearRegression(),
            {}
        ),

        "Ridge": (
            Ridge(),
            {
                "model__alpha": [
                    0.001, 0.01, 0.1, 1, 10, 100
                ]
            }
        ),

        "Lasso": (
            Lasso(max_iter=20000),
            {
                "model__alpha": [
                    0.001, 0.01, 0.1, 1, 10
                ]
            }
        )
    }

    searches = {}
    comparison = []

    print("\nPART C: REVENUE MODEL TUNING")

    for name, (model, parameters) in model_spaces.items():

        pipe = Pipeline([
            ("preprocess", prep),
            ("model", model)
        ])

        search = GridSearchCV(
            estimator=pipe,
            param_grid=parameters,
            scoring="neg_mean_absolute_error",
            cv=cv,
            n_jobs=-1,
            refit=True
        )

        search.fit(X_tr, y_tr)

        searches[name] = search

        comparison.append({
            "model": name,
            "cv_mae_mean_inr": float(-search.best_score_),
            "best_parameters": json.dumps(search.best_params_)
        })

        print(
            f"{name}: CV MAE = {-search.best_score_:.4f}"
        )

    # ---------------------------------------------------------
    # STEP 7: DUMMY BASELINE
    # ---------------------------------------------------------

    dummy = DummyRegressor(
        strategy="median"
    )

    dummy_pipe = Pipeline([
        ("preprocess", prep),
        ("model", dummy)
    ])

    dummy_scores = -cross_val_score(
        dummy_pipe,
        X_tr,
        y_tr,
        cv=cv,
        scoring="neg_mean_absolute_error"
    )

    comparison.append({
        "model": "DummyMedianBaseline",
        "cv_mae_mean_inr": float(dummy_scores.mean()),
        "best_parameters": "{}"
    })

    # ---------------------------------------------------------
    # STEP 8: SELECT BEST REGRESSION MODEL
    # ---------------------------------------------------------

    comparison_df = pd.DataFrame(
        comparison
    ).sort_values(
        "cv_mae_mean_inr"
    )

    # GridSearchCV stores MAE as negative MAE.
    # Higher best_score_ means lower actual MAE.

    best_name = max(
        searches,
        key=lambda name: searches[name].best_score_
    )

    best_search = searches[best_name]
    best_pipe = best_search.best_estimator_

    # ---------------------------------------------------------
    # STEP 9: VALIDATION EVALUATION
    # ---------------------------------------------------------

    validation_predictions = best_pipe.predict(X_te)

    model_metrics = calculate_metrics(
        y_te,
        validation_predictions
    )

    # Evaluate dummy baseline on the same validation data.

    dummy_pipe.fit(X_tr, y_tr)

    baseline_predictions = dummy_pipe.predict(X_te)

    baseline_metrics = calculate_metrics(
        y_te,
        baseline_predictions
    )

    metrics = {
        "selected_model": best_name,
        "best_parameters": best_search.best_params_,
        "validation_rows": int(len(y_te)),
        "training_rows": int(len(y_tr)),
        "selected_model_validation": model_metrics,
        "dummy_baseline_validation": baseline_metrics
    }

    # ---------------------------------------------------------
    # STEP 10: REFIT MODEL ON ALL ELIGIBLE TRAINING DATA
    # ---------------------------------------------------------

    best_pipe.fit(
        X_train_all,
        y_train_all
    )

    # Estimate next-cycle recharge for every subscriber.
    # Negative recharge predictions are clipped to zero.

    predicted_recharge = np.maximum(
        best_pipe.predict(X),
        0
    )

    # ---------------------------------------------------------
    # STEP 11: LOAD CHURN PROBABILITIES
    # ---------------------------------------------------------

    churn_bundle = joblib.load(CHURN_MODEL)

    churn_pipe = churn_bundle["pipeline"]
    churn_threshold = float(churn_bundle["threshold"])

    churn_X = features.drop(
        columns=["subscriber_id", "churned"],
        errors="ignore"
    )

    churn_probability = churn_pipe.predict_proba(
        churn_X
    )[:, 1]

    # ---------------------------------------------------------
    # STEP 12: CALCULATE REVENUE AT RISK
    # ---------------------------------------------------------

    scored = segments[
        ["subscriber_id", "segment", "cluster_id"]
    ].copy()

    scored["churn_probability"] = churn_probability

    scored["predicted_next_cycle_recharge_inr"] = (
        predicted_recharge
    )

    scored["revenue_at_risk_inr"] = (
        churn_probability * predicted_recharge
    )

    scored["risk_band"] = [
        "High" if p >= churn_threshold
        else (
            "Medium" if p >= churn_threshold * 0.65
            else "Low"
        )
        for p in churn_probability
    ]

    # ---------------------------------------------------------
    # STEP 13: ADD TENURE AND FAILED RECHARGE INFORMATION
    # ---------------------------------------------------------

    failed = pd.read_csv(
        ROOT / "data" / "clean" / "recharges.csv"
    )

    failed["recharge_date"] = pd.to_datetime(
        failed["recharge_date"],
        errors="coerce"
    )

    failed["status"] = (
        failed["status"].astype(str).str.lower()
    )

    six_months = failed.loc[
        (failed["recharge_date"] >= pd.Timestamp("2025-10-01"))
        & (failed["recharge_date"] <= pd.Timestamp("2026-03-31"))
        & (failed["status"] == "failed")
    ].groupby("subscriber_id").size()

    tenure = subscribers.set_index(
        "subscriber_id"
    )["tenure_months"]

    scored["tenure_months"] = scored[
        "subscriber_id"
    ].map(tenure)

    scored["failed_recharges_6m"] = scored[
        "subscriber_id"
    ].map(six_months).fillna(0).astype(int)

    # ---------------------------------------------------------
    # STEP 14: RECOMMEND RETENTION ACTIONS
    # ---------------------------------------------------------

    high_revenue_cutoff = scored[
        "revenue_at_risk_inr"
    ].quantile(0.75)

    scored["recommended_action"] = scored.apply(
        lambda row: assign_retention_action(
            row,
            high_revenue_cutoff
        ),
        axis=1
    )

    # ---------------------------------------------------------
    # STEP 15: RANK SUBSCRIBERS
    # ---------------------------------------------------------

    scored = scored.sort_values(
        "revenue_at_risk_inr",
        ascending=False
    )

    scored["retention_rank"] = range(
        1,
        len(scored) + 1
    )

    # ---------------------------------------------------------
    # STEP 16: SAVE OUTPUTS
    # ---------------------------------------------------------

    scored.to_csv(
        OUT / "retention_priority.csv",
        index=False
    )

    scored.head(15).to_csv(
        OUT / "top_15_retention_priority.csv",
        index=False
    )

    comparison_df.to_csv(
        OUT / "revenue_model_comparison.csv",
        index=False
    )

    (OUT / "revenue_metrics.json").write_text(
        json.dumps(metrics, indent=2, default=str),
        encoding="utf-8"
    )

    joblib.dump(
        best_pipe,
        OUT / "revenue_model.joblib"
    )

    # ---------------------------------------------------------
    # STEP 17: DISPLAY RESULTS
    # ---------------------------------------------------------

    print("\nREVENUE MODEL RESULTS")

    print("Selected model:", best_name)

    print(
        "Selected model validation:",
        model_metrics
    )

    print(
        "Dummy baseline validation:",
        baseline_metrics
    )

    print("\nTop 15 retention priorities:")

    print(
        scored.head(15).to_string(index=False)
    )

    print("\nSaved Part C revenue outputs.")


if __name__ == "__main__":
    main()
