# Tata Play Subscriber Retention & Support Copilot

An end-to-end data analytics and AI-assisted customer retention capstone built using synthetic subscriber data. The project combines data engineering, SQL analytics, machine learning, customer segmentation, revenue-at-risk estimation, and a policy-grounded support copilot.

> **Data disclaimer:** All subscriber, recharge, and support-ticket records are synthetic and fictional. This project is an educational prototype and is not affiliated with or connected to Tata Play's actual systems.

## Project Overview

The project follows a four-part workflow, from raw subscriber data to retention recommendations.

| Part | Area | Technologies and Techniques |
|---|---|---|
| A | Data Foundation | Python, Pandas, SQLite, SQL, joins, window functions |
| B | Churn Prediction | Feature engineering, Scikit-learn pipelines, model tuning, cross-validation, threshold optimisation |
| C | Segments and Revenue | K-means, clustering evaluation, Lasso regression, revenue-at-risk ranking |
| D | Support Copilot | Prompt engineering, mock chat API, Pydantic, ChromaDB, TF-IDF, RAG |

## Repository Structure

```text
Tata-Play-Retention-Copilot/
│
├── data/
│   ├── raw/
│   ├── clean/
│   └── policies/
│
├── outputs/
│   ├── churn_model_comparison.csv
│   ├── churn_metrics.json
│   ├── churn_threshold_analysis.csv
│   ├── churn_calibration.csv
│   ├── churn_feature_importance.csv
│   ├── test_scores.csv
│   ├── cluster_evaluation.csv
│   ├── clustering_stability.csv
│   ├── segments.csv
│   ├── segment_profiles.csv
│   ├── revenue_model_comparison.csv
│   ├── revenue_metrics.json
│   ├── revenue_feature_vif.csv
│   ├── retention_priority.csv
│   ├── top_15_retention_priority.csv
│   ├── ticket_classification.csv
│   ├── ticket_classification_metrics.json
│   ├── ticket_extractions.jsonl
│   ├── rag_eval.csv
│   └── retention_briefs.jsonl
│
├── sql/
│   └── queries.sql
│
├── src/
│   ├── audit_data.py
│   ├── clean_subscribers.py
│   ├── clean_recharges.py
│   ├── create_database.py
│   ├── run_queries.py
│   ├── feature_engineering.py
│   ├── train_churn_model.py
│   ├── segment_customers.py
│   ├── revenue_at_risk.py
│   ├── llm_client.py
│   └── support_copilot.py
│
├── generate_data.py
├── mock_llm.py
├── requirements.txt
├── .gitignore
└── README.md
```

*The tree shows the main project files. Generated datasets, local databases, model files, and additional outputs may vary depending on execution. Model binaries and the local SQLite database are regenerated locally rather than committed to the repository.*

## Technology Stack

- **Programming:** Python
- **Data processing:** Pandas, NumPy
- **Database:** SQLite, SQL
- **Machine learning:** Scikit-learn
- **Model persistence:** Joblib
- **LLM response validation:** Pydantic
- **Retrieval:** ChromaDB, TF-IDF
- **Development:** VS Code, PowerShell, Git

---

# Getting Started

## Prerequisites

- Python 3.10 or later
- pip
- Git (optional)

Run all commands from the project root directory.

### 1. Clone the repository

```powershell
git clone https://github.com/nikhilgundralla2004/Tata-Play-Retention-Copilot.git
cd Tata-Play-Retention-Copilot
```

### 2. Create and activate a virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Generate synthetic datasets

```powershell
python generate_data.py
```

The generator creates synthetic subscriber records, recharge transactions, support tickets, policy documents, and evaluation data.

Expected generator summary:

```text
generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
```

---

# Part A – Data Foundation

**Objective:** Audit, clean, transform, and store subscriber and recharge data for analytical use.

### Data generation and audit

The generator creates:

- 2,400 unique subscribers.
- 13,055 raw recharge records.
- 150 support tickets.
- Five policy documents.

The raw subscriber dataset contains 15 deliberately introduced duplicate rows. The raw recharge dataset contains 60 duplicate records and 10 records with unknown subscriber IDs.

### Data cleaning

**Subscriber cleaning:**

- Removed 15 exact duplicate rows.
- Standardised city aliases.
- Standardised auto-renew values.
- Converted invalid ages into missing values.
- Preserved missing values for downstream preprocessing.

**Recharge cleaning:**

- Removed 60 duplicate records.
- Removed 10 records with unknown subscriber IDs.
- Standardised recharge statuses.
- Converted recharge amounts into numeric values.
- Rebuilt 364 invalid text amounts using the corresponding subscriber's monthly recharge amount.
- Parsed recharge dates.

### Cleaning results

| Metric | Result |
|---|---:|
| Raw subscriber rows | 2,415 |
| Clean subscriber rows | 2,400 |
| Subscriber duplicates removed | 15 |
| Raw recharge rows | 13,055 |
| Recharge duplicates removed | 60 |
| Unknown subscriber records removed | 10 |
| Clean recharge rows | 12,985 |
| Invalid recharge amounts rebuilt | 364 |

Recharge status distribution:

- Successful: 11,442
- Failed: 1,422
- Pending: 121

Total successful recharge amount: **₹6,457,573**.

### SQLite database and SQL analytics

Created a local `data/tataplay.db` database containing:

- `subscribers`
- `recharges`
- `plans`

Implemented four SQL analyses in `sql/queries.sql`:

1. Revenue by plan using aggregation and joins.
2. Subscribers without successful recharge transactions using LEFT JOIN.
3. City-wise subscriber revenue ranking using RANK, DENSE_RANK, and ROW_NUMBER.
4. Running recharge totals using SQL window functions.

The queries are executed through Python and SQLite.

### Part A outputs

- `data/clean/subscribers.csv`
- `data/clean/recharges.csv`
- `data/tataplay.db` (generated locally)
- `sql/queries.sql`

---

# Part B – Churn Prediction

**Objective:** Predict whether a subscriber will churn during the generated April 2026 target period using information available through 31 March 2026.

### Feature engineering

`src/feature_engineering.py` aggregates recharge activity up to the snapshot date and combines it with subscriber attributes.

Features include:

- Recharge transaction count.
- Successful, failed, and pending recharge counts.
- Total successful recharge amount.
- Average successful recharge amount.
- Days since last recharge.
- Successful recharge ratio.
- Subscriber plan and tenure.
- Viewing behaviour.
- Payment mode and support-call attributes.

The churn target is excluded from model input features. Future next-cycle recharge information is also excluded. `closure_request_logged` is excluded because it can reveal information recorded during the cancellation process.

### Preprocessing and model training

`src/train_churn_model.py` uses:

- Stratified 80/20 train-test split.
- Median imputation for numerical features.
- Most-frequent imputation for categorical features.
- Numerical scaling.
- One-hot encoding.
- Scikit-learn pipelines.

Preprocessing is fitted within the model pipeline to prevent test-set information from entering training.

### Model comparison

The project compares:

- Logistic Regression.
- Random Forest.
- HistGradientBoosting.

Stratified cross-validation ROC-AUC is used for model selection.

The selected model is Logistic Regression with `C = 0.1`.

### Decision threshold optimisation

The decision threshold is selected using out-of-fold training probabilities and an illustrative business-cost function:

- False Negative (missed churner): ₹500
- False Positive (incorrectly flagged subscriber): ₹50

These are assumed educational cost values, not actual Tata Play retention costs.

The selected threshold is **0.34**. This lower threshold prioritises identifying more potential churners, accepting additional false-positive predictions.

### Part B – Measured Results

| Metric | Test result |
|---|---:|
| Accuracy | 0.6604 |
| Precision | 0.3790 |
| Recall | 0.9126 |
| F1-score | 0.5356 |
| ROC-AUC | 0.8654 |
| PR-AUC | 0.6868 |
| Balanced accuracy | 0.7521 |
| Brier score | 0.1589 |
| Estimated test business cost | ₹12,200 |

**Confusion matrix:**

| | Predicted no churn | Predicted churn |
|---|---:|---:|
| Actual no churn | 223 | 154 |
| Actual churn | 9 | 94 |

The model identified 94 of the 103 churners in the test set and missed 9. However, it also flagged 154 subscribers who did not churn.

This demonstrates the trade-off between recall and precision when using a cost-sensitive threshold. The estimated business cost is calculated using the illustrative assumptions above and does not represent measured financial savings.

### Part B outputs

- `data/clean/churn_features.csv`
- `outputs/test_scores.csv`
- `outputs/churn_model_comparison.csv`
- `outputs/churn_metrics.json`
- `outputs/churn_threshold_analysis.csv`
- `outputs/churn_calibration.csv`
- `outputs/churn_feature_importance.csv`

---

# Part C – Customer Segmentation & Revenue at Risk

**Objective:** Identify subscriber groups, estimate next-cycle recharge revenue, and prioritise subscribers for retention attention.

## 1. Customer segmentation

`src/segment_customers.py` applies K-means clustering with four clusters after preprocessing subscriber features.

Cluster profiles include:

- Subscriber count.
- Average monthly recharge.
- Average tenure.
- Average churn probability.
- Failed recharge activity.
- High-risk subscriber count.

Descriptive segment labels include:

- At-Risk
- Premium
- Engaged
- Value

These names are interpretations of the generated cluster profiles, not predefined ground-truth categories.

### Clustering evaluation

The project evaluates K-means solutions for K = 2 through K = 8 using inertia, silhouette score, and Davies-Bouldin index.

| K | Silhouette score | Davies-Bouldin index |
|---:|---:|---:|
| 2 | 0.2145 | 1.7031 |
| 3 | 0.1966 | 1.6366 |
| 4 | 0.1520 | 2.0100 |
| 5 | 0.1539 | 1.8239 |
| 6 | 0.1627 | 1.6934 |
| 7 | 0.1448 | 1.7807 |
| 8 | 0.1264 | 2.0227 |

The four-cluster solution is retained for the business interpretation and consistency of the downstream workflow. It is not the best solution according to the silhouette or Davies-Bouldin metrics.

The relatively low silhouette scores indicate overlapping clusters. Therefore, the segments should be interpreted as approximate business groupings rather than sharply separated customer types.

### Clustering stability

The selected four-cluster solution was evaluated across five random seeds.

| Seed | Adjusted Rand Index (ARI) |
|---:|---:|
| 10 | 1.0000 |
| 20 | 0.9977 |
| 30 | 1.0000 |
| 42 | 0.9989 |
| 50 | 1.0000 |

The high ARI values indicate that the clustering result is highly reproducible across these runs. Stability does not necessarily imply strong separation between clusters.

### Segment profiles

| Segment | Subscribers | Avg. recharge (₹) | Avg. tenure (months) | Avg. churn probability |
|---|---:|---:|---:|---:|
| At-Risk | 304 | 504.58 | 1.90 | 0.6524 |
| Premium | 512 | 921.04 | 34.56 | 0.2250 |
| Engaged | 809 | 573.06 | 24.90 | 0.3384 |
| Value | 775 | 321.23 | 19.99 | 0.4614 |

The At-Risk segment has the highest average churn probability and a particularly short average tenure. The Premium segment has the highest average recharge and lowest average churn probability.

These labels are descriptive interpretations of the observed cluster profiles.

## 2. Revenue prediction

`src/revenue_at_risk.py` predicts next-cycle recharge amounts using non-churned subscribers with observed next-cycle recharge values.

Models compared:

- Linear Regression
- Ridge Regression
- Lasso Regression

Cross-validation MAE is used for model comparison. The selected model is evaluated using a held-out validation set.

### Model comparison

| Model | Cross-validation MAE (₹) |
|---|---:|
| Linear Regression | 19.3087 |
| Ridge Regression | 19.3042 |
| Lasso Regression | 18.9591 |

**Selected model: Lasso Regression**

Best parameter: `alpha = 1`.

### Revenue model evaluation

| Metric | Lasso model | Dummy baseline |
|---|---:|---:|
| MAE (₹) | 19.99 | 242.79 |
| RMSE (₹) | 24.54 | 296.64 |
| R-squared | 0.9931 | -0.0102 |

Dataset split:

- Training rows: 1,508
- Validation rows: 378

The Lasso model achieved a substantially lower validation MAE than the median DummyRegressor baseline on this synthetic dataset.

## 3. Revenue-at-risk calculation

The project estimates expected revenue at risk using:

```text
Revenue at Risk =
Churn Probability × Predicted Next-Cycle Recharge
```

This is an expected-value prioritisation estimate, not a guaranteed financial loss.

The script also calculates failed recharge counts over the six-month observation window and creates a ranked retention-priority list.

### Top retention-priority example

The highest-ranked subscriber in the generated output had:

| Attribute | Value |
|---|---:|
| Churn probability | 95.46% |
| Predicted next-cycle recharge | ₹1,214.77 |
| Estimated revenue at risk | ₹1,159.64 |
| Risk band | High |
| Retention rank | 1 |

The recharge regression model is trained on subscribers with observed next-cycle recharge amounts. Applying it to churned subscribers involves extrapolation because their actual next-cycle recharge amounts are unavailable.

Revenue-at-risk rankings are therefore estimates for prioritising retention activity, not confirmed lost revenue.

### Part C outputs

- `outputs/segments.csv`
- `outputs/segment_profiles.csv`
- `outputs/cluster_evaluation.csv`
- `outputs/clustering_stability.csv`
- `outputs/revenue_model_comparison.csv`
- `outputs/revenue_feature_vif.csv`
- `outputs/revenue_metrics.json`
- `outputs/retention_priority.csv`
- `outputs/top_15_retention_priority.csv`

---

# Part D – Support Copilot

**Objective:** Assist support teams with ticket classification, structured information extraction, policy-grounded question answering, and retention recommendations.

## 1. Offline LLM client

`mock_llm.py` acts as an offline stand-in for a chat-completion service. `src/llm_client.py` provides a shared request client.

The implementation demonstrates:

- Chat-completion request structure.
- Bearer authorization headers.
- HTTP status handling.
- HTTP 429 retry handling.
- Truncated-response detection.

The mock runs locally and does not require an external API key or internet connection.

**Important:** This is a simulated LLM workflow, not a production integration with a hosted language model.

## 2. Ticket classification

Three classification approaches are compared:

| Approach | Description |
|---|---|
| Weak-label | Local keyword-based classification |
| Zero-shot | Model classification without labelled examples |
| Few-shot | Model classification with labelled examples |

Few-shot examples are loaded from `data/raw/few_shot_examples.csv`.

The model is instructed to return a ticket category, and predictions are evaluated against the synthetic ticket labels.

### Measured results

| Method | Accuracy |
|---|---:|
| Weak-label | 86.00% |
| Zero-shot | 84.00% |
| Few-shot | 96.67% |

Few-shot classification achieved the highest accuracy in this evaluation dataset.

## 3. Structured ticket extraction

Pydantic validates extracted ticket information.

Fields:

- `subscriber_id`
- `category`
- `urgency`
- `wants_refund`

The extraction workflow handles:

- Invalid JSON responses.
- Invalid category labels.
- Urgency values outside the permitted range.
- Validation-error correction prompts.
- Retry attempts.
- Placeholder ticket records.

### Measured results

| Metric | Result |
|---|---:|
| Total tickets | 150 |
| Successfully extracted | 146 |
| Skipped placeholders | 4 |
| Final extraction failures | 0 |

Output: `outputs/ticket_extractions.jsonl`.

## 4. Policy RAG assistant

The policy assistant processes five policy documents and creates 38 sentence-level policy chunks.

Retrieval uses:

- TF-IDF embeddings.
- ChromaDB vector storage.
- Cosine-distance filtering.
- Policy-term overlap checks.
- Question expansion for selected paraphrases.

The assistant is instructed to answer using retrieved policy context and abstain when the available policy does not support an answer.

**Evaluation result: 16/16 correct.**

This score applies to the project's evaluation dataset and does not guarantee perfect responses to unseen questions.

Output: `outputs/rag_eval.csv`.

## 5. Retention recommendation briefs

The retention workflow uses the top 15 priority subscribers from Part C.

It combines:

- Subscriber ID.
- Risk band.
- Customer segment.
- Churn probability.
- Predicted next-cycle recharge.
- Revenue at risk.
- Retention rank.
- Tenure.
- Failed recharge count.
- Closure-request status.
- Retention-offer policy.

The recommendation rules follow the policy:

| Condition | Policy recommendation |
|---|---|
| High risk and 3+ failed recharges | Auto-renew setup call and 7-day grace extension |
| High risk and tenure of at least 12 months, with fewer than 3 failed recharges | 15% loyalty discount on the next three recharges |
| High risk and tenure below 12 months, with fewer than 3 failed recharges | Free add-on pack for 2 months |
| Closure request without High risk | Refer for individual retention-desk assessment |

The workflow also records:

- Eligibility reason.
- Eligibility status.
- Required verification.
- Approval status.
- Policy source.

### Measured results

| Recommendation | Subscribers |
|---|---:|
| Auto-renew + grace extension | 5 |
| Free add-on pack | 2 |
| 15% loyalty discount | 8 |
| **Total** | **15** |

All 15 briefs have pending eligibility verification and pending retention-desk approval.

A consistency check confirmed:

- 15/15 retention ranks matched.
- 15/15 risk bands matched.
- 15/15 revenue-at-risk values matched.
- 15/15 policy sources matched.

**Total: 60/60 consistency checks passed.**

The dataset does not contain previous-offer history, active-offer status, or coupon status. Therefore, the 180-day offer restriction and other offer-combination restrictions must be verified manually before an offer is approved.

Recommendations are not equivalent to approved or activated offers.

Output: `outputs/retention_briefs.jsonl`.

### Part D outputs

- `outputs/ticket_classification.csv`
- `outputs/ticket_classification_metrics.json`
- `outputs/ticket_extractions.jsonl`
- `outputs/rag_eval.csv`
- `outputs/retention_briefs.jsonl`

---

# Running the Project

Run the scripts in dependency order from the repository root.

### Part A – Data Foundation

```powershell
python src/audit_data.py
python src/clean_subscribers.py
python src/clean_recharges.py
python src/create_database.py
python src/run_queries.py
```

### Part B – Churn Prediction

```powershell
python src/feature_engineering.py
python src/train_churn_model.py
```

### Part C – Segmentation and Revenue at Risk

```powershell
python src/segment_customers.py
python src/revenue_at_risk.py
```

### Part D – Support Copilot

```powershell
python src/support_copilot.py
```

Part D should be run after Parts A–C because it uses generated ticket, policy, churn, and retention-priority data.

---

# Limitations

1. All data is synthetic and does not represent actual Tata Play customers.
2. Churn predictions are based on one generated target period and need validation across multiple time periods.
3. The churn threshold uses illustrative false-positive and false-negative costs, not actual business intervention costs.
4. The K-means clusters have limited separation, even though their assignments are highly reproducible.
5. Revenue-at-risk values are expected-value estimates, not guaranteed lost revenue.
6. The revenue model is trained on non-churned subscribers; predictions for churned subscribers involve extrapolation.
7. The offline mock LLM is not a substitute for evaluating a real hosted LLM.
8. TF-IDF provides lexical rather than deep semantic embeddings.
9. The 180-day previous-offer restriction cannot be automatically verified without offer-history data.
10. Active-offer and coupon restrictions also require additional data.
11. Retention recommendations require human approval; offer activation is not implemented.
12. SQLite and in-memory ChromaDB are used for this educational prototype, not production-scale deployment.

# Future Improvements

- Validate churn models using chronological holdout periods.
- Tune intervention thresholds using actual retention costs and business objectives.
- Add model explainability using feature importance or SHAP.
- Investigate alternative cluster counts and additional segmentation features.
- Compare semantic embedding models for policy retrieval.
- Integrate a real LLM with structured-output support.
- Add offer-history, active-offer, and coupon-status data.
- Implement retention-desk approval and audit logging.
- Build REST APIs and a support-agent dashboard.
- Evaluate on real, appropriately governed and anonymised operational data.

# Reproducibility

The project separates data generation, preprocessing, model training, evaluation, retrieval, and recommendation generation into individual scripts.

Reported metrics are based on the generated project outputs. Results should be regenerated by running the corresponding scripts rather than assuming that saved model files or evaluation results will remain unchanged across different environments.

The local SQLite database and trained `.joblib` model files are generated by the project and are not required to be committed to GitHub. Run the relevant scripts to recreate them.

---

## Author

**Tata Play Subscriber Retention & Support Copilot**

A synthetic-data capstone demonstrating data engineering, SQL, machine learning, customer analytics, retrieval-augmented generation, and policy-based decision support.
