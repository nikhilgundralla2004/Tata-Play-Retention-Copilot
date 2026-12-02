# Tata Play Subscriber Retention & Support Copilot

## Overview

One tool in four connected parts: (A) clean the raw exports into a SQLite database, (B) predict which subscribers will cancel in April 2026, (C) segment subscribers and rank the revenue at risk, (D) a support copilot with ticket classification, validated extraction, policy retrieval and retention briefs.

All data is synthetic and fictional. Every language-model call uses the supplied offline `mock_llm.py`. `generate_data.py` and `mock_llm.py` are unmodified.

| Path | Contents |
|---|---|
| `src/` | All source code; `features.py` is shared by Part B and the copilot |
| `sql/queries.sql` | The four SQL queries |
| `data/` | Raw data, clean tables, policies, `tataplay.db` |
| `outputs/` | Saved model, scores, segments, priority list, Part D results |

## Reproduce

Python 3.12 (tested with 3.12.10). Run from the repository root (Windows PowerShell shown; on macOS or Linux activate with `source venv/bin/activate`). The first run of step 14 downloads the embedding model once.

1. `python -m venv venv`
2. `.\venv\Scripts\Activate.ps1`
3. `python -m pip install -r requirements.txt`
4. `python generate_data.py`
5. `python src/audit_data.py`
6. `python src/clean_subscribers.py`
7. `python src/clean_recharges.py`
8. `python src/create_database.py`
9. `python src/run_queries.py`
10. `python src/feature_engineering.py`
11. `python src/train_churn_model.py`
12. `python src/segment_customers.py`
13. `python src/revenue_at_risk.py`
14. `python src/rag.py`
15. `python src/llm_demo.py`
16. `python src/classify_tickets.py`
17. `python src/extract_tickets.py`
18. `python src/copilot.py`

Steps 14 and 18 write their measured results into the marked blocks of this README. If PyTorch 2.6 or newer cannot be installed, set `EMBEDDING=onnx` (PowerShell: `$env:EMBEDDING="onnx"`) before steps 14 and 18.

Versions used: pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, joblib 1.6.0, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, sentence-transformers 6.3.0.

## Part A

### Audit

`subscribers.csv`: 2,415 rows, 17 columns.

| Column | Type | Missing | Missing % |
|---|---|---:|---:|
| subscriber_id | text | 0 | 0.00 |
| city | text | 0 | 0.00 |
| plan_id | text | 0 | 0.00 |
| tenure_months | integer | 0 | 0.00 |
| age | float | 99 | 4.10 |
| payment_mode | text | 116 | 4.80 |
| auto_renew | text | 0 | 0.00 |
| add_on_count | integer | 0 | 0.00 |
| monthly_recharge_inr | integer | 0 | 0.00 |
| hours_watched_per_week | float | 0 | 0.00 |
| hd_hours_per_week | float | 0 | 0.00 |
| sports_hours_per_week | float | 0 | 0.00 |
| channels_watched | integer | 0 | 0.00 |
| support_calls_90d | integer | 0 | 0.00 |
| closure_request_logged | text | 0 | 0.00 |
| next_cycle_recharge_inr | float | 516 | 21.37 |
| churned | integer | 0 | 0.00 |

`recharges.csv`: 13,055 rows, 6 columns (recharge_id, subscriber_id, recharge_date, amount_inr, status, channel), all read as text, none with missing values (0, 0.00%).

| Finding | Count |
|---|---:|
| Exact duplicate subscriber rows | 15 |
| Distinct subscriber_id | 2,400 |
| Blank age / ages outside 10-100 | 99 / 6 |
| Blank payment_mode | 116 |
| Distinct raw city / auto_renew spellings | 22 / 6 |
| Blank next_cycle_recharge_inr | 516 |
| Exact duplicate recharge rows | 60 |
| Distinct recharge_id | 12,995 |
| amount_inr not a plain number | 366 |
| Distinct raw status spellings | 6 |
| Recharge rows with unknown subscriber_id | 10 |

### Cleaning rules and effect

| Rule | Values or rows changed |
|---|---:|
| Remove exact duplicate subscriber rows (2,400 remain) | 15 rows |
| Trim city, ignore case, map old names to seven cities | 892 values |
| Map auto_renew to Yes / No | 695 values |
| Set ages outside 10-100 to missing | 6 values |
| Remove exact duplicate recharge rows | 60 rows |
| Remove recharges of unknown subscribers (12,985 remain) | 10 rows |
| Lower-case status | 5,099 values |
| Rebuild non-numeric amounts from monthly_recharge_inr | 364 values |
| Parse recharge_date as a date | 12,985 values |

After cleaning: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156; auto_renew No 1,355 / Yes 1,045; 104 missing ages and 114 missing payment modes; 514 churned (21.42%). Status: success 11,442, failed 1,422, pending 121. Successful recharge total: INR 6,457,573.

**No missing value was filled in Part A.** Imputation happens inside the Part B pipeline, fitted on training rows only, so that no test row can influence a filled value.

### Q1: revenue by plan

| Plan | Revenue (INR) | Average (INR) | Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

A pandas groupby confirms the Premium revenue of INR 1,471,199.

### Q2: never successfully recharged

76 subscribers, of whom 68 have tenure_months = 0. An INNER JOIN keeps only subscribers that match at least one successful recharge, so these 76 would vanish without any error. The LEFT JOIN keeps them with a NULL recharge key, which is what we filter on.

### Q3: ranking within each city

| City | Bengaluru | Chennai | Delhi | Hyderabad | Kolkata | Mumbai | Pune |
|---|---:|---:|---:|---:|---:|---:|---:|
| Subscribers with RANK() = 1 | 10 | 10 | 5 | 5 | 2 | 6 | 4 |

ROW_NUMBER() = 1 is exactly one subscriber in every city.

| Kolkata subscriber | Total (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For "the top spender per city" as a single row I would use ROW_NUMBER() with the subscriber_id tie-break, because RANK() and DENSE_RANK() return every tied subscriber and so give more than one name per city.

### Q4: running total for TP00010

| Date | Amount | Running total |
|---|---:|---:|
| 2025-10-15 | 498 | 498 |
| 2025-12-15 | 498 | 996 |
| 2026-01-15 | 498 | 1,494 |
| 2026-02-15 | 498 | 1,992 |
| 2026-03-13 | 498 | 2,490 |

## Part B

### Framing

| Question | Answer |
|---|---|
| Decision driven | Which subscribers get a retention contact before April 2026 |
| Who acts, and how | The retention desk calls flagged subscribers with an offer instead of waiting for a closure request |
| Target column | `churned` |
| Target type | Category (binary: 1 cancelled, 0 stayed) |
| Cost of a wrong prediction | Missed churner INR 1,200; needless offer INR 300 |

Class balance: 514 of 2,400 churned (21.42%).

### Features, split and leakage

Twelve numeric and four categorical features; recency_days is missing for 76 subscribers.

| Set | Rows | Churners | Purpose |
|---|---:|---:|---|
| Train | 1,440 | 308 | Fit preprocessing and models, run cross-validation |
| Validation | 480 | 103 | Compare models and choose the alert threshold |
| Test | 480 | 103 | Used once, after every choice is fixed |

`closure_request_logged` and `next_cycle_recharge_inr` would not be known at prediction time and are excluded from every model.

| Random forest on validation | Accuracy | Churn F1 |
|---|---:|---:|
| With the two leakage columns | 0.983 | 0.961 |
| Without them | 0.823 | 0.514 |

The leaky score comes from information recorded while or after the subscriber leaves. At prediction time that information does not exist, so the model could not reproduce the score in use.

### Preprocessing

31 output columns; learned median age 38.0; scaler mean tenure 22.65 against a full-data mean of 22.46. They differ because the scaler saw only the training rows. A code assertion confirms no missing value remains after the transform.

### Baselines and overfitting (validation)

| Model | Train accuracy | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Majority class ("stays") | - | 0.785 | 0 | 0 | 0 |
| Logistic regression | 0.833 | 0.833 | 0.646 | 0.495 | 0.560 |
| Unrestricted decision tree | 1.000 | 0.750 | 0.429 | 0.495 | 0.460 |
| Default random forest | 1.000 | 0.823 | 0.625 | 0.437 | 0.514 |

| Tree max_depth | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train accuracy | 0.815 | 0.832 | 0.839 | 0.844 | 0.863 | 0.883 | 0.908 | 0.924 | 0.944 | 0.957 |
| Validation F1 | 0.434 | 0.413 | 0.408 | 0.422 | 0.529 | 0.545 | 0.488 | 0.489 | 0.468 | 0.440 |

Beyond depth 6 training accuracy keeps rising while validation F1 falls, so the extra splits are learning noise. A greedy tree takes the best split at each node without looking ahead or being penalised for size, so it keeps carving until it memorises the training rows.

### Cross-validated tuning (training rows only)

Random forest grid: 45 combinations, 225 fits.

| Model | Best parameters | Mean CV F1 | Std |
|---|---|---:|---:|
| Logistic regression | C = 100 | 0.507 | 0.035 |
| Random forest | max_depth = 8, max_features = 5, n_estimators = 100 | 0.439 | 0.061 |

Logistic regression is more consistent across folds, which means its performance depends less on which subscribers happen to be in the training sample.

### Threshold by cost, then one test evaluation

| Model | Threshold | Validation cost | TN | FP | FN | TP | Precision | Recall | F1 | Test cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random forest | 0.30 | 53,100 | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 |
| Logistic regression | 0.20 | 56,400 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |

Reference policies on the test set: no action INR 123,600; offer everybody INR 113,100.

**Selected: random forest**, because it has the lower validation cost (INR 53,100 against 56,400). It also raises fewer needless offers, which keeps the desk's workload down. Logistic regression is easier to explain, since each feature has one signed coefficient, and it happened to be cheaper on the test set; the selection was not changed, because choosing by test results would leak the test set into the decision. The selected model's test cost is 44% of the no-action cost.

### Explanation

| Random forest feature | Importance | Business reading |
|---|---:|---|
| num__support_calls_90d | 0.196 | Repeated support calls are the strongest warning sign |
| num__recency_days | 0.091 | A long gap since the last successful recharge signals disengagement |
| num__tenure_months | 0.082 | Newer subscribers are less settled |
| num__n_success_6m | 0.079 | Regular successful recharges indicate a habit of staying |
| num__hd_hours_per_week | 0.067 | Viewing engagement relates to staying |

| Logistic regression coefficient | Value | Business reading |
|---|---:|---|
| support_calls_90d | +1.07 | More calls, higher churn risk |
| tenure_months | -0.51 | Longer tenure, lower risk |
| n_failed_6m | +0.21 | Failed recharges raise risk |

The selected pipeline is saved to `outputs/churn_model.joblib`; the reloaded pipeline reproduces the test predictions exactly. `outputs/test_scores.csv` has 480 rows.

**No imputer, scaler, encoder or threshold search saw test rows.** Order of use: (1) training rows fit the preprocessing and models and run cross-validation; (2) validation rows compare models and set the threshold; (3) test rows are scored last. Models are not refitted afterwards.

## Part C

### K-means

Features: tenure_months, hours_watched_per_week, monthly_recharge_inr, standardised, all 2,400 subscribers.

| K | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Inertia | 3728.2 | 2813.0 | 2193.9 | 1781.1 | 1502.5 | 1292.8 | 1191.4 |
| Silhouette | 0.420 | 0.346 | 0.340 | 0.343 | 0.344 | 0.364 | 0.336 |

K = 8 has lower inertia than K = 2 because more centroids always put points closer to one of them. K = 2 has the best silhouette because one broad two-way split gives the most separated groups, but two groups are too coarse to act on. **K = 4** is chosen: inertia still drops substantially up to 4 and more slowly afterwards, silhouettes for 3 to 5 are nearly equal, and four groups map to four distinct actions.

| Segment | Size | Tenure (months) | Weekly hours | Monthly recharge (INR) | Churn | Action |
|---|---:|---:|---:|---:|---:|---|
| At-Risk | 784 | 6.3 | 14.9 | 513.5 | 32.8% | Onboarding call and auto-renew setup |
| Premium | 480 | 34.2 | 33.6 | 942.3 | 10.6% | Priority service and loyalty benefits |
| Engaged | 543 | 34.2 | 22.2 | 559.7 | 13.4% | Offer an HD or Premium upgrade |
| Value | 593 | 23.6 | 7.1 | 301.3 | 22.4% | Low-cost bundles and recharge reminders |

Cluster numbers are labels with no order. The churn label describes segments only and was not used to build them.

New subscriber (4 months, 15 hours, INR 520), scaled to (-1.206, -0.323, -0.143): distances At-Risk 0.153, Value 1.708, Engaged 2.094, Premium 3.117. Nearest is **At-Risk**, and `kmeans.predict` agrees.

### Collinearity

| | hours | HD | sports | channels |
|---|---:|---:|---:|---:|
| hours | 1.000 | 0.979 | 0.947 | 0.938 |
| HD | 0.979 | 1.000 | 0.927 | 0.921 |
| sports | 0.947 | 0.927 | 1.000 | 0.891 |
| channels | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs above 0.9: hours-HD, hours-sports, hours-channels, HD-sports, HD-channels.

### Spend model (non-churned only: 1,508 train, 378 test)

| Model | Best alpha | CV R² | Test R² | MAE | RMSE |
|---|---:|---:|---:|---:|---:|
| Linear regression | - | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941 | 0.9930 | 20.11 | 24.65 |

Lasso sets tenure_months, hours_watched_per_week and channels_watched exactly to zero. A feature that is largely duplicated by correlated ones adds little extra fit, so the L1 penalty on its coefficient costs more than it gains and it is dropped.

### Coefficient stability (five 80% subsamples, np.std with ddof=0)

| Model | Std of the hours coefficient |
|---|---:|
| Linear regression | 1.95 |
| Ridge (alpha = 30) | 0.90 |

With correlated features, individual coefficients change noticeably with the sample (and can change sign), so they should not be read as the separate effect of each feature, even when predictions are accurate.

### Revenue at risk

`revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr`, using the best Ridge pipeline. The top 15 are in `outputs/retention_priority.csv`: total revenue at risk **INR 8,716.53**, and **12 of the 15** actually churned.

This list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.

## Part D

### 1. API client (`src/llm_client.py`)

Retries only on 429 (at most 3, waiting 0.05 × 2ⁿ seconds), raises at once on other errors, and notes `finish_reason = "length"`. **Live mode:** set `LLM_MODE=live` and `LLM_API_KEY` in the environment to use `requests.post` against the real URL. No key is stored in the code.

| Demonstration | Result |
|---|---|
| (a) No Authorization header / wrong URL | 401 / 404 |
| (b) max_tokens = 3 | finish_reason "length" |
| (c) "What is my name?" alone / with history | "I do not know your name." / "Your name is Asha." |
| (d) 30 calls | 3 rate limits recovered, 33 calls to post |

### 2. Ticket classification (146 readable tickets)

| Prompt | Valid labels | Correct | Accuracy | Rate limits recovered |
|---|---:|---:|---:|---:|
| Weak | 0 | 0 | 0% | 18 |
| Zero-shot | 146 | 123 | 84.25% | 18 |
| Few-shot | 146 | 142 | 97.26% | 18 |

| Ticket | True | Few-shot | Text |
|---|---|---|---|
| T0041 | plan_change | billing | My last recharge went through fine, now I want to move to the Premium plan. |
| T0094 | cancellation | signal | I want to cancel my subscription because the picture keeps freezing. |
| T0110 | signal | cancellation | I do not want to cancel, but there is no signal since last night. |
| T0136 | signal | cancellation | I do not want to cancel, but there is no signal since last night. Please help. |

All four mention two intents. I would instruct the model to label the action the customer is asking for and to ignore topics mentioned in passing or negated, with a few mixed-intent examples. Tickets where two intents remain plausible would go to a person.

Chain-of-thought is worth its extra tokens when the label needs several steps of reasoning, such as weighing conflicting intents or applying conditional rules. Here most tickets carry one plain intent and the output is a single label, so it is not needed.

### 3. Structured extraction

Pydantic converts `"3"` to `3`; `urgency=9` raises `less_than_equal` on `urgency`; `category="refund"` raises `literal_error` on `category`.

| Outcome | Tickets |
|---|---:|
| Valid on first attempt | 118 |
| Valid after one retry | 28 |
| manual_review (the four `...` tickets) | 4 |

32 first-attempt failures: 12 JSON wrapped in chatty prose and 4 unreadable tickets (not valid JSON), 6 urgency 7 and 10 category outside the list (schema). 23 rate limits recovered. Of 146 valid records, 31 have wants_refund true and 75 a null subscriber_id. In production, manual_review tickets would go to a human queue with the original text and error, and their rate would be monitored.

### 4. Policy retrieval assistant (`src/rag.py`)

400/60 chunking gives 13 chunks: cancellation 2, plan change 3, recharge and refund 3, retention offers 3, technical support 2. Chroma runs in memory with cosine distance. Answers use only the retrieved context; below the threshold the fallback is returned without calling the model. The ungrounded prompt has no threshold.

<!-- RAG:START -->
| Measure | Result |
|---|---|
| Embedding function | SentenceTransformerEmbeddingFunction (all-MiniLM-L6-v2) |
| Chunks at 400/60 | 13 |
| Correct file in top 3 | 12 of 12 |
| Correct file at top 1 | 12 of 12 |
| Answerable top-1 similarity | 0.334 to 0.637 (mean 0.514) |
| Unanswerable top-1 similarities | 0.069, -0.047, 0.295, 0.304 |
| Keyword baseline, top-1 correct | 9 of 12 |
| Rejection threshold | 0.319 |
| Window between the ranges | 0.030 |
| Grounded answers containing the fact | 12 of 12 |
| Unanswerable questions given the fallback | 4 of 4 |
| Distinct ungrounded answers over 16 questions | 1 |

The two ranges do not overlap. The threshold has only 0.015 of margin on each side, so a different embedding build could flip a borderline question.

The unanswerable question closest to being accepted was "Is international roaming available on the mobile app?" (similarity 0.304, nearest file plan_change_policy.txt).

| Chunk size / overlap | Chunks | Fact in top-3 chunks | Grounded answers with the fact |
|---|---:|---:|---:|
| 400 / 60 | 13 | 12 of 12 | 12 of 12 |
| 200 / 30 | 25 | 11 of 12 | 8 of 12 |
<!-- RAG:END -->

Meaning-based search matches a question to a policy sentence that uses different words, such as "top-up" for "recharge". Keyword matching counts only identical words, so shared generic words can pull it to the wrong file.

The closest unanswerable question was about international roaming on the mobile app (0.304, nearest file plan_change_policy.txt). It likely scores high because it asks about a service feature, much like the plan and add-on rules, although no policy mentions roaming. Smaller chunks split a rule from the words that identify what it applies to, so the chunk holding the fact can rank lower or reach the model as an incomplete sentence.

### 5. Retention briefs (`src/copilot.py`)

Each brief takes tenure and failed recharges from SQLite, re-scores the subscriber with the saved model (asserting agreement to 4 decimals), retrieves three policy chunks and validates the reply with `RetentionBrief` plus consistency checks.

| Condition (policy rule) | Offer |
|---|---|
| High and 3 or more failed recharges | Auto-renew setup call and 7 day grace extension |
| Otherwise High and tenure of 12 months or more | 15 percent loyalty discount on the next three recharges |
| Otherwise High | Free add-on pack for 2 months |
| Medium or Low | No offer |

Risk band: High at 0.40 or more, Medium at 0.20 or more, otherwise Low.

<!-- BRIEFS:START -->
- Valid briefs: 15 of 15
- Briefs that follow the policy rule: 15 of 15
- Per risk band: High 14, Medium 1

| Recommended action | Briefs |
|---|---:|
| Offer a free add-on pack for 2 months. | 6 |
| Offer an auto-renew setup call and a 7 day grace extension. | 4 |
| Offer a loyalty discount of 15 percent on the next three recharges. | 4 |
| No retention offer applies; keep monitoring the account. | 1 |

| Subscriber | Probability | Band | Tenure | Failed | Recommended action | Source |
|---|---:|---|---:|---:|---|---|
| TP00798 | 0.818 | High | 13 | 3 | Offer an auto-renew setup call and a 7 day grace extension. | retention_offers_policy.txt |
| TP02346 | 0.727 | High | 52 | 4 | Offer an auto-renew setup call and a 7 day grace extension. | retention_offers_policy.txt |
| TP02228 | 0.583 | High | 22 | 1 | Offer a loyalty discount of 15 percent on the next three recharges. | retention_offers_policy.txt |
| TP00923 | 0.532 | High | 46 | 1 | Offer a loyalty discount of 15 percent on the next three recharges. | retention_offers_policy.txt |
| TP00986 | 0.705 | High | 0 | 0 | Offer a free add-on pack for 2 months. | retention_offers_policy.txt |
| TP00453 | 0.576 | High | 6 | 1 | Offer a free add-on pack for 2 months. | retention_offers_policy.txt |
| TP00061 | 0.689 | High | 0 | 0 | Offer a free add-on pack for 2 months. | retention_offers_policy.txt |
| TP01620 | 0.653 | High | 5 | 1 | Offer a free add-on pack for 2 months. | retention_offers_policy.txt |
| TP00188 | 0.657 | High | 38 | 3 | Offer an auto-renew setup call and a 7 day grace extension. | retention_offers_policy.txt |
| TP02317 | 0.443 | High | 34 | 2 | Offer a loyalty discount of 15 percent on the next three recharges. | retention_offers_policy.txt |
| TP01548 | 0.366 | Medium | 34 | 2 | No retention offer applies; keep monitoring the account. | retention_offers_policy.txt |
| TP01015 | 0.402 | High | 16 | 2 | Offer a loyalty discount of 15 percent on the next three recharges. | retention_offers_policy.txt |
| TP00834 | 0.651 | High | 10 | 2 | Offer a free add-on pack for 2 months. | retention_offers_policy.txt |
| TP00447 | 0.443 | High | 1 | 0 | Offer a free add-on pack for 2 months. | retention_offers_policy.txt |
| TP02113 | 0.745 | High | 50 | 3 | Offer an auto-renew setup call and a 7 day grace extension. | retention_offers_policy.txt |
<!-- BRIEFS:END -->

## Limitations and Next Steps

**Limitations**

1. All data is synthetic, so the results say nothing about real subscribers.
2. There is a single time window; the model is not validated on a later month.
3. The language model is a deterministic mock, so classification and answer quality would differ with a real model.
4. The priority list uses test-set subscribers whose outcomes are already known.
5. The retrieval threshold is calibrated on the same 16 questions it is reported on, and its margin is thin.
6. The spend model is trained on subscribers who stayed, so predictions for likely churners are extrapolations.
7. The briefs do not check offers accepted in the last 180 days, active offers or coupons, because that data does not exist here.

**Next steps**

- Validate on later months and monitor drift.
- Test the retrieval threshold on new questions.
- Add offer history so eligibility can be checked automatically.
- Evaluate a real model on mixed-intent tickets before using it.