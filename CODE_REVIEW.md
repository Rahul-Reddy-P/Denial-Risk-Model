# Claim Denial Model Review

Short answer: this is not ready to ship next sprint.

The script prints a 0.917 ROC AUC and 0.928 precision and recall, which looks great on the surface. Once you strip out the leakage and fix the evaluation bug, the model's actual performance on pending claims (where we do not know payment outcomes yet) drops to 0.638 ROC AUC and 0.250 recall. It only flags 41 of 500 pending claims and misses about three-quarters of the denials.

## 1. How the script works and what it actually learns

`load_claims()` generates 10,500 synthetic claims across 2,000 patients: 10,000 closed claims from Jan 2024 to Jun 2025 (roughly 11.5% denied) and 500 pending claims from Jul 1 to Jul 5, 2025 where `denied` and `days_to_payment` are `NaN`. Under the hood, denials come from a hidden per-patient risk term (`Normal(0, 0.8)`) plus two main rules: imaging or surgery claims without prior auth (`+2.0` log-odds), and claims submitted more than 90 days after service (`+1.5` log-odds). `days_to_payment` is sampled *after* `denied` is already decided (~54 days for denied claims vs ~35 days for paid claims).

`add_features()` builds `late_filing`, `billed_amount_k`, and `patient_denial_rate` by grouping the whole dataframe by `patient_id` and taking the mean of `denied`, then fills all `NaN`s in `FEATURES` with `0`.

`main()` runs `balance(closed)` to oversample denied rows up to a 50/50 split, calls `data.sort_values("service_date")` without saving the returned dataframe, slices 80/20 by row position, trains `LogisticRegression(max_iter=1000)` on raw unscaled features, loops over thresholds on the test set using `precision_recall()`, and finally scores pending claims with `model.predict()`.

Because of those steps, the logistic regression never really learns the pre-submission risk rules. Instead, it leans on two shortcuts that vanish in production:
1. `patient_denial_rate` gets a coefficient of `+10.83` because every closed row has its own target averaged into its feature value.
2. `days_to_payment` gets `+0.05` per day because denied claims take longer to close. On pending claims, `days_to_payment` is `NaN` and gets filled to `0`, which drags every predicted denial probability way down.

## 2. Issues found (ranked by impact)

1. **Target leakage in `patient_denial_rate` (Critical)**
   `df.groupby("patient_id")["denied"].transform("mean")` runs on the full dataset before any train/test split. Each claim sees its own `denied` value and future claims for the same patient. For patients with only 1 or 2 claims, the feature practically hands the label to the model. On pending claims, 3 out of 500 claims belong to patients with no closed history at all, and `fillna(0)` treats them as zero-risk instead of using the baseline denial rate (~11.5%).

2. **Future leakage and train/serve skew in `days_to_payment` (Critical)**
   `days_to_payment` does not exist when a claim is about to be submitted. In closed claims its mean is 37.091 days (0% zeros); in pending claims `fillna(0)` turns 100% of rows into `0.0`. That inflates offline AUC and breaks live scoring.

3. **Oversampling before splitting + discarded sort (Critical)**
   Calling `balance(closed)` before the 80/20 split duplicates minority claims ~7x across both splits. Checking the resulting train and test sets shows 904 out of 2,654 unique test `claim_id`s also appear in train. On top of that, `data.sort_values("service_date")` is not assigned back to `data`, so the split is random rather than chronological, and testing on a 50/50 duplicated dataset inflates precision and shifts predicted probabilities away from the real ~11.5% base rate.

4. **Recall bug in `precision_recall()` (High)**
   Line 70 computes `recall = tp / max(tp + fp, 1)` instead of `tp + fn` (`fn` is calculated right above it and never used). As a result, the printed `Recall` (0.928) is just `Precision` printed twice. Fixing the denominator shows real recall on that test split at threshold 0.90 was 0.451. Since `F1` collapses to `Precision` when `p == r`, the loop always picks the highest threshold `0.90`.

5. **`REVIEW_CAPACITY_PER_DAY = 150` is unused + threshold mismatch (High)**
   The capacity constant at the top of the file is never referenced. Pending scoring calls `model.predict()` (hard 0.50 cutoff on a 50/50-trained model with `days_to_payment = 0`), flagging 41 of 500 claims (`Precision = 0.366`, `Recall = 0.250`). If a busy day has more than 150 risky claims, nothing caps or prioritizes the queue.

6. **Missing `missing_auth` interaction feature (Medium)**
   Denials happen when `needs_auth == 1` and `prior_auth == 0` together. Passing `needs_auth` and `prior_auth` as separate linear terms cannot isolate that condition properly.

7. **Test set threshold tuning and unscaled features (Medium)**
   Tuning `best_threshold` on `test` leaks test labels into threshold selection. Also, L2 regularization in `LogisticRegression` hits `billed_amount_k` differently than 0/1 flags because features are not standardized.

8. **No probability calibration or value ranking (Low)**
   Training on natural class counts (without oversampling) gives calibrated probabilities so you can rank holds by risk or expected denied dollars (`denial_prob * billed_amount`).

## 3. Baseline vs. fixed results

Original `claim_denial_model.py`:
- Reported test metrics (leaked, buggy recall): ROC AUC `0.917`, Threshold `0.90`, Precision `0.928`, Recall `0.928`
- Actual performance on the 500 pending claims (no post-outcome fields): ROC AUC `0.638`, Precision `0.366`, Recall `0.250`, Held `41 / 500`

Fixed `claim_denial_model_fixed.py` (60% train / 20% validation / 20% chronological holdout test):
- Holdout test (`2,000` claims): ROC AUC `0.659`, PR AUC `0.306`, Brier `0.0975`, Threshold `0.11` (picked on validation), Precision `0.221`, Recall `0.521`
- Standardized coefficients: `missing_auth` `+0.480`, `patient_denial_rate` `+0.145`, `late_filing` `+0.098`, `needs_auth` `-0.128`, `prior_auth` `+0.056`, `log_billed_amount` `-0.038`
- Pending queue (`<= 150/day`): holds `133 / 500` claims across Jul 1-5 (`36/111`, `23/84`, `21/98`, `23/101`, `30/106`)

The fixed AUC looks lower than 0.917 only because 0.917 was fake. On real pending claims without future leakage, recall more than doubles (`0.250` -> `>0.50`) and probabilities stay calibrated.

## 4. What was fixed and what is still needed before rollout

In `claim_denial_model_fixed.py`:
- Dropped `days_to_payment` from `FEATURES`.
- Replaced `patient_denial_rate` with a causal smoothed historical rate using only closed claims where `resolution_date < submit_date`, shrinking toward the training-set global prior (`PRIOR_SMOOTHING = 5.0`).
- Removed `balance()` and switched to a chronological 60/20/20 split with `sort_values("service_date")` assigned properly.
- Fixed `recall = tp / max(tp + fn, 1)` and tuned the threshold on the validation split instead of test.
- Added `missing_auth` and `log_billed_amount` inside a `StandardScaler` + `LogisticRegression` pipeline.
- Enforced `REVIEW_CAPACITY_PER_DAY = 150` per day in `apply_daily_hold_policy()`, sorting flagged claims by `denial_prob` descending.

Before turning this on in production:
- Check the live billing schema to confirm `days_to_submit`, `prior_auth`, and payer adjudication timestamps (`resolution_date`) match point-in-time availability.
- Confirm with billing ops whether the daily 150-claim cap should rank by `denial_prob` or expected denied revenue (`denial_prob * billed_amount`), and agree on the precision/recall trade-off.
- Set up monitoring for daily hold counts, actual denial rates on released vs. held claims once payer responses come back, and input drift.
