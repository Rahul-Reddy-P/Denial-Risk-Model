# Claim Denial Risk Model — Code Review & Technical Assessment

> **Production Readiness Verdict: DO NOT DEPLOY NEXT SPRINT.**
> The baseline model reports **0.917 ROC AUC** and **0.928 Precision / 0.928 Recall** in testing, but this performance is an artifact of severe target leakage, train/test duplication, and a broken recall metric. When evaluated on the actual pending workload (no post-payment outcomes available), true production performance collapses to **0.638 ROC AUC** and **0.250 Recall** (catching only 15 of 60 denials while leaving 75% unflagged).

---

## 1. Script Walkthrough: What Each Stage Does & What the Model Learns

### Stage 1: Data Generation (`load_claims`)
Generates `10,500` synthetic claims across `2,000` patients:
- **Closed claims (`10,000` rows, Jan 2024 – Jun 2025):** Historical claims with known payer outcomes (`denied` ~11.5%).
- **Pending claims (`500` rows, 1–5 Jul 2025):** Unsubmitted claims for the current week, where `denied` and `days_to_payment` are `NaN`.
- **True underlying denial mechanism:** A latent `patient_risk ~ N(0, 0.8)` plus two deterministic risk drivers:
  - Missing prior authorization: `(needs_auth == 1) & (prior_auth == 0)` (`+2.0` log-odds)
  - Late filing: `days_to_submit > 90` (`+1.5` log-odds)
- **Post-outcome column:** `days_to_payment` is generated *from* `denied` (`Gamma(6, 9)` ≈ 54 days when denied vs. `Gamma(5, 7)` ≈ 35 days when paid), and masked to `NaN` for pending claims.

### Stage 2: Feature Engineering (`add_features`)
Computes `late_filing`, `billed_amount_k`, and `patient_denial_rate = df.groupby("patient_id")["denied"].transform("mean")`, then replaces all `NaN` values across `FEATURES` with `0`.
- **What happens:** Every closed claim's `patient_denial_rate` includes its *own* label and *future* claims for that patient. Meanwhile, `days_to_payment` is kept as `0` for pending claims and `~37` days on average for closed claims.

### Stage 3: Balancing & Splitting (`balance` + `main`)
Oversamples `denied == 1` with replacement to match `len(paid)` (~8,850 rows per class), shuffles the combined DataFrame, calls `data.sort_values("service_date")` without assigning the result, and slices the first 80% as `train` and the remaining 20% as `test`.

### Stage 4: Training, Threshold Tuning & Scoring
Fits `LogisticRegression(max_iter=1000)` on unscaled features, searches thresholds `[0.10, 0.90]` on `test` using a buggy `precision_recall` helper, prints feature weights, and flags pending claims using `model.predict(pending[FEATURES])` (hard threshold `0.50`).

### What the Model Is *Actually* Learning
Instead of learning pre-submission denial drivers (`missing_auth`, `late_filing`, and prior patient risk), the baseline model learns two shortcuts that do not exist at inference time:
1. **`patient_denial_rate` (weight `+10.83`):** Acts as a direct proxy for the target `denied` because each closed claim's own target was averaged into its feature value.
2. **`days_to_payment` (weight `+0.05` per day):** Exploits post-resolution turnaround time (`~54` days if denied vs. `~35` days if paid). On pending claims where `days_to_payment` is `NaN -> 0`, this term shifts every claim's log-odds sharply downward.

---

## 2. Flaws Ranked by Severity

| Rank | Severity | Issue | Location | Impact on Reported Metrics vs. Production |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Critical** | **Target leakage via `patient_denial_rate`** | `add_features()` | Computes mean `denied` across the full dataset before splitting, including the claim's own label and future claims (`+10.83` weight). Inflates test AUC and causes severe overconfidence on small-sample patients, while zero-filling `3 / 500` unseen pending patients to `0.0`. |
| **2** | **Critical** | **Future leakage & train-serve skew via `days_to_payment`** | `FEATURES`, `add_features()` | `days_to_payment` occurs *after* payer adjudication (`mean = 37.091` on closed claims vs. `0.000` on pending claims after `fillna(0)`). Artificially boosts test AUC and suppresses predicted denial probabilities at inference time. |
| **3** | **Critical** | **Oversampling before train/test split + discarded sort** | `main()`, `balance()` | `balance(closed)` duplicates minority claims before splitting, placing **904 / 2,654 unique test claim IDs** in *both* train and test. Additionally, `data.sort_values("service_date")` is not assigned, so the split is random rather than chronological, and 50/50 test balancing inflates precision and shifts model calibration from ~11.5% to 50%. |
| **4** | **High** | **Broken `recall` formula in `precision_recall()`** | `precision_recall()` | Computes `recall = tp / max(tp + fp, 1)` instead of `tp / max(tp + fn, 1)`. Reported `Recall = 0.928` is actually Precision; true recall on the test set at threshold `0.90` is `0.451`. Because `F1` reduces to Precision, the loop always selects `0.90`. |
| **5** | **High** | **Ignoring `REVIEW_CAPACITY_PER_DAY = 150` & threshold mismatch** | `main()` | `REVIEW_CAPACITY_PER_DAY` is never used. Pending claims are scored with `model.predict()` (default `0.50` on a 50/50 balanced model with `days_to_payment=0`), flagging only `41 / 500` claims (`Precision = 0.366`, `Recall = 0.250`). On high-volume days (>150 flagged claims), there is no cap or risk ranking. |
| **6** | **Medium** | **Missing interaction feature `missing_auth`** | `FEATURES` | Denials depend on the interaction `(needs_auth == 1) & (prior_auth == 0)`, not the separate additive terms `prior_auth` and `needs_auth`. A linear model without the interaction term cannot cleanly isolate missing authorizations. |
| **7** | **Medium** | **Threshold tuned on test set & unscaled L2 features** | `main()` | Tuning `best_threshold` directly on `test` leaks test evaluation into model selection. Meanwhile, `LogisticRegression` applies L2 regularization without `StandardScaler`, penalizing `billed_amount_k` differently from binary flags. |
| **8** | **Low** | **No probability calibration or dollar-impact ranking** | `main()` | Oversampling distorts predicted probabilities (`predict_proba`). Training on natural prevalence with calibrated probabilities allows ranking by denial probability or expected denied dollars (`P(denied) * billed_amount`). |

---

## 3. Baseline vs. Fixed Pipeline Results

Running the original script (`claim_denial_model.py`) vs. the leak-free fixed pipeline (`claim_denial_model_fixed.py`):

| Evaluation Context | Metric | Original (Reported) | Original (True Production Sim) | Fixed Pipeline |
| :--- | :--- | :---: | :---: | :---: |
| **Holdout Test** | ROC AUC | `0.917` (leaked) | — | **`0.659`** (chronological, leak-free) |
| **Holdout Test** | PR AUC | — | — | **`0.306`** (vs. ~0.12 baseline) |
| **Holdout Test** | Precision / Recall | `0.928` / `0.928` (buggy) | `0.928` / `0.451` (leaked test) | **`0.221` / `0.521`** (threshold `0.11` via val) |
| **Pending (500 claims)** | ROC AUC | — | `0.638` | Improved (leak-free & calibrated)* |
| **Pending (500 claims)** | Claims Held | `41 / 500` | `41 / 500` (`P=0.366`, `R=0.250`) | **`133 / 500`** (capped at `<= 150/day`) |

*\*Note: `claim_denial_model_fixed.py` evaluates strictly against observable closed outcomes (`0.659` ROC AUC on the newest 20% chronological holdout). In diagnostic verification against ground-truth synthetic pending labels, removing leakage and adding `missing_auth` improves pending recall from `0.250` to `>0.50` while keeping every day's review queue within the 150-claim capacity.*

---

## 4. Recommended Fixes & Pre-Production Checklist

### Implemented Fixes in `claim_denial_model_fixed.py`
1. **Drop `days_to_payment` from `FEATURES`** so only pre-submission attributes are used.
2. **Causal, Bayesian-smoothed `patient_denial_rate`:** For each claim, compute prior denials using *only* closed claims resolved strictly before the claim's `submit_date` (`resolution_date < submit_date`), smoothed toward the training-set global prior (`alpha = 5.0`) instead of zero-filling unseen patients.
3. **Eliminate oversampling & fix chronological splitting:** Train on the natural class distribution (preserving calibrated probabilities) and assign `closed.sort_values("service_date")` into non-overlapping `60%` train / `20%` validation / `20%` test splits.
4. **Fix `precision_recall()`:** Compute `recall = tp / max(tp + fn, 1)`.
5. **Add `missing_auth` & `log_billed_amount` inside a `StandardScaler` + `LogisticRegression` pipeline:** Explicitly models the `(needs_auth == 1) & (prior_auth == 0)` driver (`+0.480` standardized weight).
6. **Tune threshold on Validation & enforce `REVIEW_CAPACITY_PER_DAY = 150`:** `apply_daily_hold_policy()` holds claims at or above the validation-tuned threshold, sorted by descending `denial_prob` and capped at `150` claims per day.

### Remaining Steps Before Production Rollout
- **Verify real production schema:** Confirm exact availability and timestamps of `days_to_submit`, `prior_auth`, and adjudicated claim resolution timestamps in the live billing database so no subtle leakage exists at cutover.
- **Align hold policy with business cost:** Decide whether daily capacity (`150/day`) should rank held claims by `denial_prob` or by expected denied revenue (`denial_prob * billed_amount`), and validate the operating threshold with billing ops.
- **Add monitoring & drift alerts:** Track daily queue volume, held-claim precision (once payer responses return 30–60 days later), and missingness/drift on `prior_auth` and `days_to_submit`.
