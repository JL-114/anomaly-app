# Transaction Monitor

A Streamlit application for scoring financial transactions using a pre-trained `IsolationForest` model (`model.joblib`) calibrated against historical reference data (`history.csv`), without retraining or modifying `model.joblib`.

## How the App Works

1. **Model & Baseline Setup:** Loads the pre-trained bundle from `model.joblib` (`model`, `history_scores`, and `features`: `log_amount`, `amount_ratio`, `transactions_last_hour`, `log_gap`, `log_age`) and computes the historical maximum score (`hist_max_score`).
2. **Review Cutoff Slider:** A sidebar slider (`1%` to `10%`, default `4%`) sets the anomaly score cutoff from `np.percentile(history_scores, 100 - pct)` (around `0.566` at the default `4%` setting). Transactions scoring above the cutoff are routed to review.
3. **Tab 1 — Check One Transaction:** Lets a user enter `amount`, `customer_typical_amount`, `transactions_last_hour`, `minutes_since_previous`, and `account_age_days`, computes the five engineered features, scores the transaction with `IsolationForest`, displays `REVIEW` or `OK` along with its historical unusualness percentile, and surfaces any relevant OOD/scale warnings.
4. **Tab 2 — Live Stream:** Reads `new_transactions.csv` and replays rows one at a time at `Slow`, `Medium`, or `Fast` speed, updating live progress counts, a **Sent to review** table, a **Quarantined (invalid) rows** table, and optional `needs_review` summary metrics when present in the CSV.

## Added Protections

### 1. Live Stream File, Schema & Row Validation (Failure #1)
* **Missing File & Schema Guardrails:** Checks that `new_transactions.csv` exists and contains all required columns (`transaction_id`, `amount`, `customer_typical_amount`, `transactions_last_hour`, `minutes_since_previous`, `account_age_days`), stopping cleanly with `st.stop()` and clear fix instructions instead of crashing with an unhandled exception.
* **Row-Level Quarantine (`validate_inputs`):** Validates every row before feature engineering or scoring—catching missing/`NaN`/non-finite/non-numeric values, `customer_typical_amount <= 0` (preventing `inf` in `amount / typical`), and negative values in `amount`, `minutes_since_previous`, or `account_age_days` (preventing invalid `np.log1p` inputs). Invalid rows are placed in **Quarantined (invalid) rows** with the exact error and fix step rather than being scored or labeled `OK` or `REVIEW`.

### 2. Out-of-Distribution (OOD) / Unit & Scale Warning (Failure #3)
* **Scale, Velocity & Score Range Checks (`evaluate_ood_warnings`):** Without altering `model.joblib` or blocking valid scoring, the app flags transactions where:
  * `amount / customer_typical_amount >= 10.0` (near/above `history.csv`'s 99th percentile of `9.89`), instructing reviewers to verify currency units (dollars vs. cents) and customer spending context.
  * `transactions_last_hour >= 12` (above `history.csv`'s 99th percentile of `11`), instructing reviewers to check for duplicate retries, batch uploads, or automated bursts.
  * `score > hist_max_score` (`~0.721`), instructing reviewers to treat the score as outside historical norms and review transaction details manually.

## Running Locally & Deploying

* **Run locally:** Place `app.py`, `model.joblib`, and `new_transactions.csv` in the same folder, install dependencies (`pip install -r requirements.txt`), and run `streamlit run app.py`.
* **Deploy:** Push `app.py`, unchanged `model.joblib`, `requirements.txt`, and `new_transactions.csv` to GitHub and deploy on Streamlit Community Cloud with `app.py` as the entry point.
