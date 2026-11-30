import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Transaction Monitor', layout='wide')

#validation check for livestream/new transaction
REQUIRED_STREAM_COLS = [
    'transaction_id',
    'amount',
    'customer_typical_amount',
    'transactions_last_hour',
    'minutes_since_previous',
    'account_age_days',
]

# ---- load the trained model (made in the Colab notebook) ----
bundle = joblib.load('model.joblib')
model = bundle['model']
history_scores = bundle['history_scores']
features = bundle['features']

#max historical anomaly score for out-of range checks
hist_max_score = float(np.max(history_scores))

#Return validation errors before feature engineering or scoring
def validate_inputs(amount, typical, last_hour, gap, age):
    errors = []
    fields = {
        'amount': amount,
        'customer_typical_amount': typical,
        'transactions_last_hour': last_hour,
        'minutes_since_previous': gap,
        'account_age_days': age,
    }
    for name, val in fields.items():
        if val is None or pd.isna(val):
            errors.append(f"'{name}' is missing (NaN).")
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            errors.append(f"'{name}' is not a valid number.")
            continue
        if not np.isfinite(fval):
            errors.append(f"'{name}' is infinite.")

    if errors:
        return errors

    if float(typical) <= 0:
        errors.append("'customer_typical_amount' must be greater than 0 to avoid division by zero.")
    if float(amount) < 0:
        errors.append("'amount' must be at least 0 for log1p.")
    if float(gap) < 0:
        errors.append("'minutes_since_previous' must be at least 0 for log1p.")
    if float(age) < 0:
        errors.append("'account_age_days' must be at least 0 for log1p.")
    return errors
    
def score(amount, typical, last_hour, gap, age):
    """Turn one transaction into the five features and return its anomaly score."""
    row = pd.DataFrame([{
        'log_amount': np.log1p(amount),
        'amount_ratio': amount / typical,
        'transactions_last_hour': last_hour,
        'log_gap': np.log1p(gap),
        'log_age': np.log1p(age),
    }])[features]
    return -model.score_samples(row)[0]

#implement OOD warnings and next steps
def evaluate_ood_warnings(amount, typical, last_hour, score_val):
    ood_warnings = []
    ratio = float(amount) / float(typical)

    if ratio >= 10.0:
        ood_warnings.append(
            f"OOD / Scale Warning: Amount (${float(amount):,.2f}) is {ratio:.1f}x "
            f"typical (${float(typical):,.2f}), near or above 99% of training history. "
            "What to do next: Verify currency units (dollars vs. cents) and confirm "
            "customer spending context before taking action."
        )
    if float(last_hour) >= 12:
        ood_warnings.append(
            f"OOD / Velocity Warning: {int(float(last_hour))} transactions in the "
            "last hour exceeds 99% of training history. What to do next: Check for "
            "duplicate retries, batch uploads, or automated activity."
        )
    if float(score_val) > hist_max_score:
        ood_warnings.append(
            f"OOD / Score Range Warning: Score ({score_val:.3f}) is above the "
            f"highest score in training history ({hist_max_score:.3f}). What to do "
            "next: Treat as outside historical norms and review transaction details manually."
        )

    return ood_warnings

# ---- sidebar: the review budget ----
st.title('Transaction Monitor')
st.write('Each new transaction is scored by Isolation Forest. '
         'If the score is above the cutoff, it goes to review.')

pct = st.sidebar.slider('Send this share of transactions to review (%)', 1, 10, 4)
cutoff = np.percentile(history_scores, 100 - pct)
st.sidebar.write(f'Score cutoff: **{cutoff:.3f}**')
st.sidebar.caption('The cutoff is set from past transactions: '
                   'a transaction scoring above it is more unusual than the top '
                   f'{pct}% of history.')

tab1, tab2 = st.tabs(['Check one transaction', 'Live stream'])

# ---- tab 1: type in one transaction ----
with tab1:
    c1, c2 = st.columns(2)
    amount = c1.number_input('Amount ($)', min_value=1.0, value=60.0)
    typical = c1.number_input("Customer's typical amount ($)", min_value=1.0, value=50.0)
    last_hour = c1.number_input('Transactions in the last hour', min_value=0, value=1)
    gap = c2.number_input('Minutes since previous transaction', min_value=0.0, value=120.0)
    age = c2.number_input('Account age (days)', min_value=0, value=700)

    if st.button('Score this transaction'):
        s = score(amount, typical, last_hour, gap, age)
        ood_warnings = evaluate_ood_warnings(amount, typical, last_hour, s)
        if s > cutoff:
            st.error(f'REVIEW  (score {s:.3f}, cutoff {cutoff:.3f})')
        else:
            st.success(f'OK  (score {s:.3f}, cutoff {cutoff:.3f})')
        share = (history_scores < s).mean() * 100
        st.write(f'This is more unusual than {share:.0f}% of past transactions.')

        for w in ood_warnings:
            st.warning(w)

# ---- tab 2: transactions arriving one by one ----
with tab2:
    st.write('Press the button. The app receives the new transactions one at a time '
             'and scores each one as it arrives.')
    speed = st.select_slider('Speed', options=['Slow', 'Medium', 'Fast'], value='Medium')
    pause = {'Slow': 0.5, 'Medium': 0.15, 'Fast': 0.02}[speed]

    if st.button('Start the stream'):
        try:
            stream = pd.read_csv('new_transactions.csv')
        except FileNotFoundError:
            st.error("Stream stopped: 'new_transactions.csv' was not found.")
            st.info("What to do next: Place 'new_transactions.csv' in the app/repository folder and start the stream again.")
            st.stop()

        missing_cols = [c for c in REQUIRED_STREAM_COLS if c not in stream.columns]
        if missing_cols:
            st.error(f"Stream stopped: missing required column(s): {', '.join(missing_cols)}.")
            st.info(f"What to do next: Include all required columns ({', '.join(REQUIRED_STREAM_COLS)}) in 'new_transactions.csv' and retry.")
            st.stop()

        box = st.empty()
        counts = st.empty()
        notes_area = st.container()
        st.subheader('Sent to review')
        table = st.empty()
        st.subheader('Quarantined (invalid) rows')
        quarantined_table = st.empty()

        flagged = []
        quarantined = []
        scored_valid = 0

        for i, r in stream.iterrows():
            tx_id = r.get('transaction_id', f'row-{i}')
            errs = validate_inputs(
                r['amount'], r['customer_typical_amount'],
                r['transactions_last_hour'], r['minutes_since_previous'],
                r['account_age_days']
            )
            if errs:
                quarantined.append({
                    'row': i,
                    'id': tx_id,
                    'issue': '; '.join(errs),
                    'next_step': 'Fix invalid/zero/missing field in CSV and re-run.'
                })
                box.warning(f"{tx_id}: quarantined ({'; '.join(errs)})")
                quarantined_table.dataframe(pd.DataFrame(quarantined), hide_index=True)
            else:
                scored_valid += 1
                amt_val = float(r['amount'])
                typ_val = float(r['customer_typical_amount'])
                lh_val = float(r['transactions_last_hour'])
                gap_val = float(r['minutes_since_previous'])
                age_val = float(r['account_age_days'])

                s = score(amt_val, typ_val, lh_val, gap_val, age_val)
                ood_warnings = evaluate_ood_warnings(amt_val, typ_val, lh_val, s)
                msg = f"{tx_id}: ${amt_val:.2f}  score {s:.3f}"
                if s > cutoff:
                    flagged.append({
                        'id': tx_id,
                        'amount': amt_val,
                        'typical': typ_val,
                        'last_hour': int(lh_val),
                        'score': round(s, 3),
                        'ood_flag': 'Yes' if ood_warnings else 'No',
                    })
                    box.error(msg + '  ->  REVIEW')
                else:
                    box.info(msg + '  ->  ok')

                if ood_warnings:
                    with notes_area:
                        for w in ood_warnings:
                            st.warning(f"{tx_id}: {w}")

                if flagged:
                    table.dataframe(pd.DataFrame(flagged), hide_index=True)

            counts.write(
                f"Processed **{i + 1}** of {len(stream)} "
                f"(valid scored: **{scored_valid}**, sent to review: **{len(flagged)}**, quarantined: **{len(quarantined)}**)"
            )
            time.sleep(pause)

        st.success(f'Done. {len(flagged)} of {scored_valid} valid transactions were sent to review.')

        if 'needs_review' in stream.columns:
            valid_mask = stream.apply(
                lambda r: len(validate_inputs(
                    r['amount'], r['customer_typical_amount'],
                    r['transactions_last_hour'], r['minutes_since_previous'],
                    r['account_age_days']
                )) == 0,
                axis=1
            )
            answer = stream.loc[valid_mask].set_index('transaction_id')['needs_review']
            hits = sum(int(answer.get(f['id'], 0)) for f in flagged)
            st.write(f'{hits} of the {len(flagged)} flagged transactions really needed '
                     f'review. In total, {int(answer.sum())} valid transactions needed review.')
