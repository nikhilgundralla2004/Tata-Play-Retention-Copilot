# Tata Play Subscriber Retention & Support Copilot

An end-to-end synthetic-data capstone that combines data engineering, SQL analytics, churn prediction, customer segmentation, revenue-at-risk estimation and an offline AI-assisted support copilot.

> **Data note:** All subscriber, recharge and ticket records are synthetic and fictional. Monetary values are INR. This is an educational prototype, not an actual Tata Play system.

## Project Overview

| Part | Area | Main techniques |
|---|---|---|
| A | Data Foundation | Python, Pandas, SQLite, SQL joins and window functions |
| B | Churn Prediction | Feature engineering, Scikit-learn pipelines, classification, cross-validation |
| C | Segments and Revenue | K-means, Linear Regression, Ridge, Lasso, revenue-at-risk ranking |
| D | Support Copilot | Prompt engineering, mock chat API, Pydantic, ChromaDB, TF-IDF retrieval, RAG |

## Repository Structure

```text
Tata-Play-Retention-Copilot/
├── data/
│   ├── raw/
│   ├── clean/
│   └── policies/
├── outputs/
├── sql/
│   └── queries.sql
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
├── generate_data.py
├── mock_llm.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Reproduce the Project

Run commands from the repository root in PowerShell.

### 1. Create and activate the virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

If you maintain dependencies manually, the project needs:

```powershell
pip install pandas numpy scikit-learn joblib pydantic chromadb
```

### 3. Generate the synthetic datasets

```powershell
python generate_data.py
```

Expected generator summary:

```text
generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
```

The generator also creates `plans.csv`, `few_shot_examples.csv` and `policy_eval.csv` in `data/raw/`.

### 4. Run Part A – Data Foundation

```powershell
python src/audit_data.py
python src/clean_subscribers.py
python src/clean_recharges.py
python src/create_database.py
python src/run_queries.py
```

Part A creates cleaned subscriber/recharge files and `data/tataplay.db`. It includes four SQL analyses: revenue by plan, subscribers without successful recharges, city-wise revenue ranking and running recharge totals.

### 5. Run Part B – Churn Prediction

Run in this order:

```powershell
python src/feature_engineering.py
python src/train_churn_model.py
```

Generated outputs:

- `data/clean/churn_features.csv`
- `outputs/churn_model.joblib`
- `outputs/test_scores.csv`
- `outputs/churn_model_comparison.csv`
- `outputs/churn_metrics.json`

### 6. Run Part C – Segmentation and Revenue at Risk

Run after Part B:

```powershell
python src/segment_customers.py
python src/revenue_at_risk.py
```

Generated outputs:

- `outputs/segments.csv`
- `outputs/segment_profiles.csv`
- `outputs/segmentation_model.joblib`
- `outputs/revenue_model.joblib`
- `outputs/revenue_model_comparison.csv`
- `outputs/revenue_feature_vif.csv` (numeric-feature multicollinearity diagnostic)
- `outputs/revenue_metrics.json`
- `outputs/retention_priority.csv`
- `outputs/top_15_retention_priority.csv`

### 7. Run Part D – Support Copilot

Run after Part C:

```powershell
python src/support_copilot.py
```

Generated outputs:

- `outputs/ticket_classification.csv`
- `outputs/ticket_classification_metrics.json`
- `outputs/ticket_extractions.jsonl`
- `outputs/rag_eval.csv`
- `outputs/retention_briefs.jsonl`

The mock LLM runs locally and does not require an API key or internet connection. ChromaDB stores policy chunk vectors in an in-memory collection; TF-IDF supplies local embeddings, so no external embedding model download is needed.

---

# Part A – Data Foundation

**Status: Completed.**

### Data generation and audit

The generator creates 2,400 unique subscribers, recharge transactions, 150 support tickets and five policy documents. The raw subscriber file contains 2,415 rows because 15 exact duplicates are deliberately introduced. The raw recharge file contains 13,055 rows, including 60 duplicates and 10 rows for unknown subscriber IDs.

### Raw data audit

**Subscribers:** 2,415 rows × 17 columns, 15 exact duplicate rows and 2,400 distinct subscriber IDs.

| Column | Type | Missing values |
|---|---|---:|
| subscriber_id | string | 0 |
| city | string | 0 |
| plan_id | string | 0 |
| tenure_months | integer | 0 |
| age | float | 99 |
| payment_mode | string | 116 |
| auto_renew | string | 0 |
| add_on_count | integer | 0 |
| monthly_recharge_inr | integer | 0 |
| hours_watched_per_week | float | 0 |
| hd_hours_per_week | float | 0 |
| sports_hours_per_week | float | 0 |
| channels_watched | integer | 0 |
| support_calls_90d | integer | 0 |
| closure_request_logged | string | 0 |
| next_cycle_recharge_inr | float | 516 |
| churned | integer | 0 |

**Recharges:** 13,055 rows × 6 columns, 60 exact duplicate rows, 12,995 distinct recharge IDs and no missing values in the raw file.

### Subscriber cleaning

- Removed 15 exact duplicate rows.
- Standardised city aliases: Bangalore → Bengaluru, Bombay → Mumbai, Madras → Chennai, Calcutta → Kolkata, New Delhi → Delhi and Hyd → Hyderabad.
- Standardised auto-renew values to `Yes` and `No`.
- Converted ages below 10 or above 100 into missing values.
- Preserved missing values rather than filling them during cleaning.

| Metric | Result |
|---|---:|
| Original rows | 2,415 |
| Duplicate rows removed | 15 |
| Final rows | 2,400 |
| Unique cities | 7 |
| Invalid ages converted to missing | 6 |

Final city distribution: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245 and Kolkata 156.

Auto-renew distribution: No 1,355; Yes 1,045.

After cleaning, missing values were: age 104, payment mode 114 and next-cycle recharge amount 514.

### Recharge cleaning

- Removed 60 exact duplicate records.
- Removed 10 records containing unknown subscriber IDs.
- Standardised recharge status values to lowercase.
- Converted recharge amounts into numeric values.
- Rebuilt 364 invalid text amounts using the corresponding subscriber's monthly recharge amount.
- Parsed recharge dates and retained valid successful, failed and pending transactions.

| Metric | Result |
|---|---:|
| Original rows | 13,055 |
| Duplicate records removed | 60 |
| Unknown subscriber records removed | 10 |
| Invalid amounts rebuilt | 364 |
| Final cleaned rows | 12,985 |

Recharge status distribution: success 11,442; failed 1,422; pending 121. Total successful recharge amount: **INR 6,457,573**.

### SQLite and SQL analytics

Created `data/tataplay.db` with `subscribers`, `recharges` and `plans` tables. Implemented four SQL queries in `sql/queries.sql`:

1. **Revenue by plan:** Premium generated the highest successful recharge revenue (INR 1,471,199).
2. **Subscribers without successful recharges:** 76 subscribers; 68 of them had zero tenure. Used `LEFT JOIN` to retain subscribers without matching recharge rows.
3. **City-wise revenue ranking:** ranked all 2,400 subscribers using `RANK`, `DENSE_RANK` and `ROW_NUMBER`; `subscriber_id` breaks ties for `ROW_NUMBER`.
4. **Running recharge total:** subscriber TP00010 had a cumulative successful recharge total of INR 2,490 across the displayed transactions.

The four queries were executed through Python using SQLite.

---

# Part B – Churn Prediction

**Objective:** Predict which subscribers will churn during April 2026 using information available through 31 March 2026.

### Task 1 – Define the prediction problem

The data generator defines the snapshot date as **31 March 2026** and simulates churn as the April 2026 outcome. The `churned` column is the binary target:

- `1`: churned during the target period.
- `0`: did not churn during the target period.

### Task 2 – Feature engineering

`src/feature_engineering.py` aggregates recharge records dated on or before 31 March 2026 and joins them to subscriber attributes.

Features include:

- Recharge transaction count.
- Successful, failed and pending recharge counts.
- Total successful recharge amount.
- Average successful recharge amount.
- Days since last recharge.
- Successful recharge ratio.
- Subscriber plan, tenure, viewing behaviour, payment mode and support-call attributes.

The target `churned` is not used as an input feature. `next_cycle_recharge_inr` is future information and is excluded. `closure_request_logged` is excluded because it is recorded while a subscriber is leaving and would leak the outcome.

### Task 3 – Train/test split and preprocessing

`src/train_churn_model.py` uses a stratified 80/20 train/test split. Numerical missing values are imputed with the median and scaled. Categorical missing values are imputed with the most frequent value and one-hot encoded. Preprocessing is fitted inside the Scikit-learn pipeline to prevent information from the test set entering training.

### Task 4 – Model comparison

The baseline models are:

- Logistic Regression.
- Random Forest.
- HistGradientBoosting.

Stratified cross-validation ROC-AUC on the training partition is used to select the model.

### Task 5 – Threshold and evaluation

The decision threshold is selected using out-of-fold training probabilities and the F1-score. The test set is held back for final evaluation.

Metrics saved include accuracy, precision, recall, F1-score, ROC-AUC and confusion matrix.

### Part B outputs

- `outputs/churn_model.joblib`
- `outputs/test_scores.csv`
- `outputs/churn_model_comparison.csv`
- `outputs/churn_metrics.json`

**Results:** Populate this section from `churn_metrics.json` after execution. Do not report assumed or illustrative metrics as actual results.

---

# Part C – Segments and Revenue at Risk

**Objective:** Understand subscriber groups, estimate next-cycle recharge revenue and prioritise retention actions.

### Task 1 – K-means segmentation

`src/segment_customers.py` preprocesses subscriber features and applies K-means with four clusters. Cluster profiles are calculated using subscriber count, average monthly recharge, average tenure, average churn probability and high-risk subscriber count.

Descriptive segment names (`At-Risk`, `Premium`, `Engaged` and `Value`) are assigned from the observed cluster profiles. These labels describe the dominant characteristics of each cluster; they are not ground-truth customer types.

### Task 2 – Revenue prediction

`src/revenue_at_risk.py` predicts `next_cycle_recharge_inr` using only non-churned subscribers with an observed next-cycle amount. The target column is never included among the predictors.

The script compares:

- Linear Regression.
- Ridge Regression.
- Lasso Regression.

Cross-validation MAE is used for model comparison. A held-out validation set is used to report MAE, RMSE and R-squared.

### Task 3 – Revenue at risk

For each subscriber:

`Revenue at Risk = Churn Probability × Predicted Next-Cycle Recharge`

This is an expected-value prioritisation estimate, not guaranteed lost revenue. The regression model is trained on non-churned subscribers because churned subscribers have no observed next-cycle recharge amount.

The script also calculates failed recharge count over the six-month observation window and creates a ranked retention list.

### Part C outputs

- `outputs/segments.csv`
- `outputs/segment_profiles.csv`
- `outputs/retention_priority.csv`
- `outputs/top_15_retention_priority.csv`
- `outputs/revenue_model_comparison.csv`
- `outputs/revenue_feature_vif.csv` (numeric-feature multicollinearity diagnostic)
- `outputs/revenue_metrics.json`
- `outputs/revenue_model.joblib`
- `outputs/segmentation_model.joblib`

**Results:** Add actual cluster profiles, regression metrics and the top revenue-at-risk findings after execution.

---

# Part D – Support Copilot

**Objective:** Assist support teams with ticket categorisation, structured information extraction, policy-grounded answers and retention recommendations.

### Task 1 – Offline LLM client and reliability

`mock_llm.py` acts as an offline stand-in for a hosted chat-completion service. `src/llm_client.py` provides a shared request client.

The client:

- Sends the required Bearer authorization header.
- Uses the expected chat-completion request structure.
- Checks HTTP status codes.
- Retries HTTP 429 responses immediately.
- Detects truncated responses.

Call `mock_llm.reset()` before each independent run or demonstration. The Part D runner resets the counter at startup.

### Task 2 – Ticket classification

`src/support_copilot.py` compares three approaches:

1. Weak baseline: transparent local keyword rules.
2. Zero-shot: model receives category definitions without examples.
3. Few-shot: model receives labelled examples from `data/raw/few_shot_examples.csv`.

Few-shot examples use the exact prompt structure:

```text
Ticket: <ticket text>
Label: <label>
```

The model is instructed to return only the label. Results are compared against `true_category` using accuracy and classification reports.

### Task 3 – Structured extraction and validation

Pydantic validates the extracted fields:

- `subscriber_id`
- `category`
- `urgency`
- `wants_refund`

If the response is malformed or violates the schema, the client sends a validation-error correction message and retries extraction. The mock is intentionally designed to produce occasional invalid responses, so validation and retry handling are part of the exercise.

### Task 4 – Policy assistant and retrieval-augmented generation

The five policy documents are split into overlapping sentence chunks. TF-IDF creates local vector embeddings, and ChromaDB stores and retrieves the chunks.

The policy assistant receives retrieved policy context and is explicitly instructed to answer using **only** that context. Questions without supporting policy information should be answered with an abstention rather than an invented policy.

`data/raw/policy_eval.csv` is used to evaluate expected source documents, expected facts and unsupported questions.

### Task 5 – Retention briefs

The top 15 subscribers from Part C are passed to the retention brief workflow. Subscriber risk band, tenure and failed recharge count are combined with the retention-offer policy context to produce structured JSON recommendations.

### Part D outputs

- `outputs/ticket_classification.csv`
- `outputs/ticket_classification_metrics.json`
- `outputs/ticket_extractions.jsonl`
- `outputs/rag_eval.csv`
- `outputs/retention_briefs.jsonl`

**Results:** Add measured classification accuracy, extraction validation success, policy retrieval evaluation and retention brief examples after execution.

---

## Limitations

1. All data is synthetic and does not represent actual Tata Play customers.
2. The churn model predicts one generated target period and needs evaluation across multiple real-world periods before production use.
3. The regression model estimates next-cycle recharge amounts from non-churned subscribers; its use for churned subscribers is an extrapolation for prioritisation.
4. K-means segment labels are descriptive interpretations of generated clusters.
5. The offline mock LLM is deterministic and is not a substitute for evaluating a real hosted language model.
6. TF-IDF embeddings are lightweight lexical representations; semantic retrieval could be improved with a suitable embedding model.
7. SQLite and the in-memory ChromaDB collection are suitable for this capstone demonstration, not a production-scale service.

## Future Improvements

- Validate the models on chronological holdout periods.
- Tune thresholds using actual retention intervention costs.
- Add explainability with feature importance or SHAP.
- Compare semantic embedding models for policy retrieval.
- Add human review and audit trails for retention recommendations.
- Build an API and dashboard for support agents.
- Evaluate with real, appropriately governed and anonymised operational data.

## Reproducibility and Results

All reported model metrics and evaluation outcomes should be generated by running the scripts. The repository intentionally separates implementation from measured results so that no unverified performance claims are presented.
