
"""Part C: spend prediction, coefficient stability, and revenue at risk."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

SUBS = ROOT / "data" / "clean" / "subscribers.csv"
FEATURES = ROOT / "data" / "clean" / "churn_features.csv"
SEGMENTS = OUT / "segments.csv"
CHURN_MODEL = OUT / "churn_model.joblib"
CHURN_TEST = OUT / "test_scores.csv"

SEED = 42

SPEND_FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]

ALPHAS = [
    0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100
]


def make_pipeline(model):
    """Create a numeric imputation and scaling pipeline for a regression model."""

    preprocess = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                SPEND_FEATURES,
            )
        ],
        remainder="drop",
    )

    return Pipeline([
        ("preprocess", preprocess),
        ("model", model),
    ])


def regression_metrics(actual, predicted):
    """Calculate R-squared, MAE, and RMSE for regression predictions."""

    return {
        "r2": float(r2_score(actual, predicted)),
        "mae_inr": float(mean_absolute_error(actual, predicted)),
        "rmse_inr": float(
            np.sqrt(mean_squared_error(actual, predicted))
        ),
    }


def main():
    """Train spend models, evaluate stability, and rank test subscribers."""

    OUT.mkdir(parents=True, exist_ok=True)

    required_files = [
        SUBS,
        FEATURES,
        SEGMENTS,
        CHURN_MODEL,
        CHURN_TEST,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing required file: {path.relative_to(ROOT)}"
            )

    subscribers = pd.read_csv(SUBS)
    features = pd.read_csv(FEATURES)
    segments = pd.read_csv(SEGMENTS)
    test_scores = pd.read_csv(CHURN_TEST)

    print("\nPART C: SPEND PREDICTION AND REVENUE AT RISK")

    # ---------------------------------------------------------
    # 1. PREPARE THE SPEND MODEL DATA
    # ---------------------------------------------------------

    target_map = subscribers.set_index(
        "subscriber_id"
    )["next_cycle_recharge_inr"]

    target = pd.to_numeric(
        features["subscriber_id"].map(target_map),
        errors="coerce",
    )

    churned = features["churned"].astype(int)

    X_all = features[SPEND_FEATURES].copy()

    for column in SPEND_FEATURES:
        X_all[column] = pd.to_numeric(
            X_all[column],
            errors="coerce",
        )

    # Train only on non-churned subscribers with known next-cycle spend.
    eligible_mask = (churned == 0) & target.notna()

    X_eligible = X_all.loc[eligible_mask].copy()
    y_eligible = target.loc[eligible_mask].copy()

    print("\nSPEND MODEL DATA")
    print("Eligible subscribers:", len(X_eligible))
    print("Predictor features:", SPEND_FEATURES)
    print("Categorical predictors: None")

    # ---------------------------------------------------------
    # 2. TRAIN / TEST SPLIT
    # ---------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X_eligible,
        y_eligible,
        test_size=0.20,
        random_state=SEED,
    )

    print("\nDATA SPLIT")
    print("Training rows:", len(X_train))
    print("Test rows:", len(X_test))

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    # ---------------------------------------------------------
    # 3. LINEAR REGRESSION BASELINE
    # ---------------------------------------------------------

    linear_pipe = make_pipeline(LinearRegression())

    linear_cv = cross_val_score(
        linear_pipe,
        X_train,
        y_train,
        scoring="r2",
        cv=cv,
        n_jobs=-1,
    )

    linear_pipe.fit(X_train, y_train)

    linear_test_predictions = linear_pipe.predict(X_test)

    # ---------------------------------------------------------
    # 4. RIDGE AND LASSO GRID SEARCH
    # ---------------------------------------------------------

    ridge_search = GridSearchCV(
        estimator=make_pipeline(Ridge()),
        param_grid={"model__alpha": ALPHAS},
        scoring="r2",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )

    lasso_search = GridSearchCV(
        estimator=make_pipeline(Lasso(max_iter=10000)),
        param_grid={"model__alpha": ALPHAS},
        scoring="r2",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )

    print("\nTUNING RIDGE")
    ridge_search.fit(X_train, y_train)

    print("Best Ridge alpha:", ridge_search.best_params_["model__alpha"])
    print("Ridge mean CV R2:", round(ridge_search.best_score_, 6))

    print("\nTUNING LASSO")
    lasso_search.fit(X_train, y_train)

    print("Best Lasso alpha:", lasso_search.best_params_["model__alpha"])
    print("Lasso mean CV R2:", round(lasso_search.best_score_, 6))

    # ---------------------------------------------------------
    # 5. COMPARE ALL THREE MODELS ON THE HELD-OUT TEST SET
    # ---------------------------------------------------------

    models = {
        "LinearRegression": {
            "pipeline": linear_pipe,
            "cv_mean_r2": float(linear_cv.mean()),
            "cv_std_r2": float(linear_cv.std()),
            "best_alpha": None,
        },
        "Ridge": {
            "pipeline": ridge_search.best_estimator_,
            "cv_mean_r2": float(ridge_search.best_score_),
            "cv_std_r2": float(ridge_search.cv_results_["std_test_score"][
                ridge_search.best_index_
            ]),
            "best_alpha": float(ridge_search.best_params_["model__alpha"]),
        },
        "Lasso": {
            "pipeline": lasso_search.best_estimator_,
            "cv_mean_r2": float(lasso_search.best_score_),
            "cv_std_r2": float(lasso_search.cv_results_["std_test_score"][
                lasso_search.best_index_
            ]),
            "best_alpha": float(lasso_search.best_params_["model__alpha"]),
        },
    }

    comparison_rows = []

    for name, details in models.items():
        pipeline = details["pipeline"]

        predictions = pipeline.predict(X_test)
        metrics = regression_metrics(y_test, predictions)

        row = {
            "model": name,
            "best_alpha": details["best_alpha"],
            "cv_mean_r2": details["cv_mean_r2"],
            "cv_std_r2": details["cv_std_r2"],
            **metrics,
        }

        comparison_rows.append(row)

    comparison = pd.DataFrame(comparison_rows)

    comparison.to_csv(
        OUT / "spend_model_comparison.csv",
        index=False,
    )

    print("\nSPEND MODEL COMPARISON")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # The assignment uses the best Ridge model for revenue-at-risk scoring.
    best_ridge = ridge_search.best_estimator_

    # ---------------------------------------------------------
    # 6. LASSO COEFFICIENTS
    # ---------------------------------------------------------

    lasso_model = lasso_search.best_estimator_.named_steps["model"]

    lasso_coefficients = pd.DataFrame({
        "feature": SPEND_FEATURES,
        "coefficient": lasso_model.coef_,
    })

    lasso_coefficients["zeroed_by_lasso"] = (
        np.isclose(lasso_coefficients["coefficient"], 0.0, atol=1e-8)
    )

    lasso_coefficients.to_csv(
        OUT / "lasso_coefficients.csv",
        index=False,
    )

    print("\nLASSO COEFFICIENTS")
    print(lasso_coefficients.to_string(index=False))

    # ---------------------------------------------------------
    # 7. COEFFICIENT STABILITY EXPERIMENT
    # ---------------------------------------------------------

    stability_rows = []

    for sample_seed in range(5):
        sample_X = X_train.sample(
            frac=0.80,
            random_state=sample_seed,
        )

        sample_y = y_train.loc[sample_X.index]

        linear_sample = make_pipeline(LinearRegression())
        ridge_sample = make_pipeline(Ridge(alpha=30))

        linear_sample.fit(sample_X, sample_y)
        ridge_sample.fit(sample_X, sample_y)

        linear_hours_coef = float(
            linear_sample.named_steps["model"].coef_[
                SPEND_FEATURES.index("hours_watched_per_week")
            ]
        )

        ridge_hours_coef = float(
            ridge_sample.named_steps["model"].coef_[
                SPEND_FEATURES.index("hours_watched_per_week")
            ]
        )

        stability_rows.append({
            "sample_seed": sample_seed,
            "linear_hours_coefficient": linear_hours_coef,
            "ridge_alpha30_hours_coefficient": ridge_hours_coef,
        })

    stability = pd.DataFrame(stability_rows)

    linear_std = float(
        stability["linear_hours_coefficient"].std(ddof=0)
    )

    ridge_std = float(
        stability["ridge_alpha30_hours_coefficient"].std(ddof=0)
    )

    stability.to_csv(
        OUT / "coefficient_stability.csv",
        index=False,
    )

    print("\nCOEFFICIENT STABILITY")
    print(stability.to_string(index=False))
    print("Linear Regression hours coefficient std:", round(linear_std, 6))
    print("Ridge alpha=30 hours coefficient std:", round(ridge_std, 6))

    # ---------------------------------------------------------
    # 8. REFIT BEST RIDGE ON ALL ELIGIBLE SUBSCRIBERS
    # ---------------------------------------------------------

    best_ridge.fit(X_eligible, y_eligible)

    # Predict next-cycle recharge for every subscriber, including churned.
    all_recharge_predictions = np.maximum(
        best_ridge.predict(X_all),
        0,
    )

    recharge_prediction_map = pd.Series(
        all_recharge_predictions,
        index=features["subscriber_id"],
    )

    # ---------------------------------------------------------
    # 9. RE-SCORE THE PART B TEST SUBSCRIBERS
    # ---------------------------------------------------------

    churn_bundle = joblib.load(CHURN_MODEL)
    churn_pipeline = churn_bundle["pipeline"]

    # Preserve the exact feature order used by the Part B pipeline.
    churn_X_all = features.drop(
        columns=["subscriber_id", "churned"],
    )

    probability_all = churn_pipeline.predict_proba(
        churn_X_all
    )[:, 1]

    probability_map = pd.Series(
        probability_all,
        index=features["subscriber_id"],
    )

    test_ids = test_scores["subscriber_id"].tolist()

    if len(test_ids) != 480:
        raise ValueError(
            f"Expected 480 Part B test subscribers, found {len(test_ids)}."
        )

    rescored_probabilities = probability_map.loc[test_ids].to_numpy()
    saved_probabilities = test_scores[
        "churn_probability"
    ].to_numpy()

    # Verify probabilities agree to four decimal places.
    if not np.array_equal(
        np.round(rescored_probabilities, 4),
        np.round(saved_probabilities, 4),
    ):
        raise AssertionError(
            "Re-scored churn probabilities do not match Part B test_scores.csv."
        )

    print("\nPART B TEST PROBABILITY VERIFICATION")
    print("Test subscribers:", len(test_ids))
    print("All churn probabilities match to four decimal places.")

    # ---------------------------------------------------------
    # 10. CALCULATE REVENUE AT RISK
    # ---------------------------------------------------------

    segment_map = segments.set_index(
        "subscriber_id"
    )["segment_name"]

    priority = pd.DataFrame({
        "subscriber_id": test_ids,
        "churn_probability": rescored_probabilities,
        "predicted_next_recharge_inr": [
            float(recharge_prediction_map.loc[sid])
            for sid in test_ids
        ],
        "churned": test_scores["churned"].astype(int).to_numpy(),
    })

    priority["revenue_at_risk_inr"] = (
        priority["churn_probability"]
        * priority["predicted_next_recharge_inr"]
    )

    priority["segment_name"] = priority[
        "subscriber_id"
    ].map(segment_map)

    priority = priority[
        [
            "subscriber_id",
            "churn_probability",
            "predicted_next_recharge_inr",
            "revenue_at_risk_inr",
            "segment_name",
            "churned",
        ]
    ]

    priority = priority.sort_values(
        "revenue_at_risk_inr",
        ascending=False,
    ).head(15).reset_index(drop=True)

    priority.to_csv(
        OUT / "retention_priority.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # 11. REPORT RESULTS
    # ---------------------------------------------------------

    top15_risk_sum = float(
        priority["revenue_at_risk_inr"].sum()
    )

    top15_churned = int(
        priority["churned"].sum()
    )

    print("\nTOP 15 RETENTION PRIORITIES")
    print(priority.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\nTOP 15 SUMMARY")
    print("Subscribers:", len(priority))
    print("Total revenue at risk (INR):", round(top15_risk_sum, 2))
    print("Already churned subscribers:", top15_churned)

    if top15_churned < 9:
        print(
            "WARNING: Fewer than 9 of the top 15 are already churned. "
            "Check the model results and assignment requirement."
        )

    print("\nIMPORTANT")
    print(
        "This priority list uses the known Part B test subscribers and their "
        "observed churn outcomes. It is an illustrative analysis, not a "
        "forward-looking production priority list."
    )

    print("\nSAVED")
    print("outputs/spend_model_comparison.csv")
    print("outputs/lasso_coefficients.csv")
    print("outputs/coefficient_stability.csv")
    print("outputs/retention_priority.csv")

    print("\nPART C SPEND MODEL COMPLETED.")


if __name__ == "__main__":
    main()
