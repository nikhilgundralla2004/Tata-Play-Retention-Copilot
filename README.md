# Tata Play Subscriber Retention & Support Copilot

## Overview

The **Tata Play Subscriber Retention & Support Copilot** is a data analytics and AI capstone project designed to help a subscription-based business understand customer behaviour, predict subscriber churn, identify revenue at risk, and assist customer support operations.

The project is divided into four parts:

- **Part A – Data Foundation:** Audit, clean, store and query subscriber and recharge data.
- **Part B – Churn Prediction:** Build and evaluate machine learning models to predict subscriber churn.
- **Part C – Segments and Revenue:** Segment subscribers, predict recharge revenue and identify revenue at risk.
- **Part D – Support Copilot:** Build ticket classification, structured extraction, policy retrieval and retention recommendations.

All project data is synthetic, and monetary values are represented in Indian Rupees (INR).

---

## Reproduce

The following commands are intended to reproduce the project from the repository root.

### 1. Create and activate the virtual environment

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate synthetic data

```bash
python generate_data.py
```

Expected final output:

```text
generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
```

### 4. Run Part A scripts

```bash
python src/audit_data.py
python src/clean_subscribers.py
python src/clean_recharges.py
python src/create_database.py
python src/run_queries.py
```

### 5. Remaining project parts

Part B, Part C and Part D execution commands will be added after their implementation is completed.

---

## Part A – Data Foundation

### Task 1 – Project Setup and Data Generation

- Created a Python virtual environment.
- Installed the required Python libraries.
- Generated `requirements.txt` using `pip freeze`.
- Created `.gitignore` to exclude environment files, the virtual environment and Python cache files.
- Executed `generate_data.py` to generate the synthetic datasets.

### Task 2 – Raw Data Audit

The raw subscriber and recharge datasets were inspected using Pandas.

#### Subscribers Dataset

- **Shape:** 2,415 rows × 17 columns
- **Exact duplicate rows:** 15
- **Distinct subscriber IDs:** 2,400

**Data types:**

| Column | Data type |
|---|---|
| subscriber_id | object/string |
| city | object/string |
| plan_id | object/string |
| tenure_months | int64 |
| age | float64 |
| payment_mode | object/string |
| auto_renew | object/string |
| add_on_count | int64 |
| monthly_recharge_inr | int64 |
| hours_watched_per_week | float64 |
| hd_hours_per_week | float64 |
| sports_hours_per_week | float64 |
| channels_watched | int64 |
| support_calls_90d | int64 |
| closure_request_logged | object/string |
| next_cycle_recharge_inr | float64 |
| churned | int64 |

**Missing values:**

| Column | Missing count | Missing percentage |
|---|---:|---:|
| age | 99 | 4.10% |
| payment_mode | 116 | 4.80% |
| next_cycle_recharge_inr | 516 | 21.37% |
| All other columns | 0 | 0% |

#### Recharges Dataset

- **Shape:** 13,055 rows × 6 columns
- **Exact duplicate rows:** 60
- **Distinct recharge IDs:** 12,995

**Data types:**

| Column | Data type |
|---|---|
| recharge_id | object/string |
| subscriber_id | object/string |
| recharge_date | object/string |
| amount_inr | object/string |
| status | object/string |
| channel | object/string |

**Missing values:**

No missing values were found in the raw recharge dataset.

### Task 3 – Subscriber Data Cleaning

The following cleaning operations were performed:

1. Removed 15 exact duplicate rows.
2. Standardised city names into seven unique cities.
3. Standardised auto-renew values into `Yes` and `No`.
4. Converted ages below 10 or above 100 into missing values.
5. Preserved existing missing values instead of filling them.

**City standardisation:**

| Original value | Standardised value |
|---|---|
| Bangalore | Bengaluru |
| Bombay | Mumbai |
| Madras | Chennai |
| Calcutta | Kolkata |
| New Delhi | Delhi |
| Hyd | Hyderabad |

The remaining city names were already standardised.

**Final dataset:**

| Metric | Result |
|---|---:|
| Original rows | 2,415 |
| Duplicate rows removed | 15 |
| Cleaned rows | 2,400 |
| Unique cities | 7 |
| Invalid ages converted to missing | 6 |

**Final city distribution:**

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |
| **Total** | **2,400** |

**Auto-renew distribution:**

| Auto-renew | Subscribers |
|---|---:|
| No | 1,355 |
| Yes | 1,045 |
| **Total** | **2,400** |

After cleaning, the dataset contained 104 missing ages, 114 missing payment modes and 514 missing next-cycle recharge values. No missing values were filled.

### Task 4 – Recharge Data Cleaning

The following operations were performed:

1. Removed 60 exact duplicate records.
2. Removed 10 records containing unknown subscriber IDs.
3. Converted recharge status values into lowercase.
4. Converted recharge amounts into numeric values.
5. Rebuilt 364 invalid text amounts using the corresponding subscriber's monthly recharge amount.
6. Parsed recharge dates into datetime format.
7. Preserved all valid recharge records, including failed and pending transactions.

**Final dataset:**

| Metric | Result |
|---|---:|
| Original rows | 13,055 |
| Duplicate records removed | 60 |
| Unknown subscriber records removed | 10 |
| Invalid amounts rebuilt | 364 |
| Final cleaned rows | 12,985 |

**Recharge status distribution:**

| Status | Records |
|---|---:|
| Success | 11,442 |
| Failed | 1,422 |
| Pending | 121 |
| **Total** | **12,985** |

The total successful recharge amount was **INR 6,457,573**.

### Task 5 – SQLite Database and SQL Queries

Created the SQLite database:

`data/tataplay.db`

The database contains the following tables:

1. `subscribers`
2. `recharges`
3. `plans`

Four SQL queries were implemented in `sql/queries.sql` and executed using Python and SQLite.

#### Query 1 – Revenue by Plan

Calculated total successful recharge revenue, average recharge amount and distinct subscriber count for each plan.

| Plan | Total Revenue (INR) | Average Recharge (INR) | Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

Premium generated the highest total successful recharge revenue.

#### Query 2 – Subscribers Who Never Successfully Recharged

Used a `LEFT JOIN` to identify subscribers without any successful recharge.

**Results:**
- Subscribers who never successfully recharged: **76**
- Subscribers among them with zero tenure: **68**

A `LEFT JOIN` was used instead of an `INNER JOIN` because an inner join would exclude subscribers without matching successful recharge records.

#### Query 3 – Revenue Ranking Within Each City

Calculated each subscriber's total successful recharge revenue and ranked subscribers within their respective cities using:

- `RANK()`
- `DENSE_RANK()`
- `ROW_NUMBER()`

The `ROW_NUMBER()` ranking uses `subscriber_id` as a secondary sorting key to handle ties consistently.

**Results:**

| City | Number of Rank-1 Subscribers |
|---|---:|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

The query returned rankings for all **2,400 subscribers**.

#### Query 4 – Running Recharge Total

Calculated the cumulative successful recharge amount for subscriber `TP00010`, ordered by recharge date and recharge ID.

| Recharge ID | Recharge Date | Amount (INR) | Running Total (INR) |
|---|---|---:|---:|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

**Final running recharge total: INR 2,490.**

All four SQL queries were successfully executed through Python using SQLite.

---

## Part B – Churn Prediction

**Status: Pending implementation.**

This part focuses on predicting which subscribers are likely to churn in April 2026.

Planned tasks:

1. Frame the churn prediction problem and define the business objective.
2. Create recharge-based features and split the dataset into training, validation and test sets.
3. Identify and prevent data leakage.
4. Build preprocessing pipelines and baseline models.
5. Tune machine learning models using cross-validation.
6. Select a decision threshold based on business costs.
7. Evaluate the selected model, save it and generate test predictions.

Expected output files:

- `outputs/churn_model.joblib`
- `outputs/test_scores.csv`

Results and evaluation metrics will be added after implementation.

---

## Part C – Segments and Revenue at Risk

**Status: Pending implementation.**

This part focuses on understanding subscriber segments and estimating future revenue.

Planned tasks:

1. Apply K-means clustering to identify subscriber segments.
2. Profile and interpret each segment.
3. Identify Premium and At-Risk segments.
4. Analyse multicollinearity and compare Linear Regression, Ridge and Lasso models.
5. Estimate revenue at risk using churn probabilities and predicted next-cycle recharge amounts.
6. Identify the top 15 subscribers by revenue at risk.

Expected output files:

- `outputs/segments.csv`
- `outputs/retention_priority.csv`

Results and model evaluation metrics will be added after implementation.

---

## Part D – Support Copilot

**Status: Pending implementation.**

This part focuses on building an AI-assisted support system using prompt engineering, structured extraction, validation and retrieval-augmented generation.

Planned tasks:

1. Implement a reliable language-model client with error handling and retry logic.
2. Classify support tickets using weak, zero-shot and few-shot prompts.
3. Extract structured ticket information using Pydantic validation.
4. Build a policy assistant using document chunking, ChromaDB and retrieval.
5. Generate validated retention briefs for priority subscribers.

Expected output files:

- `outputs/ticket_classification.csv`
- `ticket_extractions.jsonl`
- `rag_eval.csv`
- `retention_briefs.jsonl`

Results and evaluation metrics will be added after implementation.

---

## Limitations and Next Steps

### Current Limitations

1. **Synthetic data:** The project uses generated data rather than real Tata Play subscriber records.
2. **Limited observation period:** The available subscriber and recharge data covers a specific time window.
3. **Missing values:** Some subscriber attributes are missing and are intentionally preserved in Part A.
4. **Single churn period:** Churn prediction focuses on April 2026 rather than multiple future periods.
5. **Database scope:** The current SQLite database is designed for this capstone dataset and is not a production-scale database.

### Next Steps

- Complete and evaluate the churn prediction models.
- Develop meaningful subscriber segments.
- Improve revenue-at-risk estimation.
- Build and evaluate the support ticket classification and policy assistant.
- Integrate the four parts into a reproducible end-to-end workflow.
- Explore deployment and integration with a production database and support system.

