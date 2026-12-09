# Claim Denial Risk Model — Code Review & Remediation

Technical review, bug/leakage analysis, and production-ready remediation for the medical billing claim denial risk prediction pipeline.

## Summary

The original `claim_denial_model.py` was scheduled for production deployment next sprint based on a reported **0.917 ROC AUC** and **0.928 Precision / Recall**. This review found multiple critical flaws—including target leakage (`days_to_payment`, non-causal `patient_denial_rate`), train/test duplication from oversampling prior to splitting (`904 / 2,654` test claims leaked into training), a discarded chronological sort, a broken recall formula (`tp / (tp + fp)`), and an ignored daily review capacity constraint (`REVIEW_CAPACITY_PER_DAY = 150`).

**Verdict:** Not ready for production as originally written. See [CODE_REVIEW.md](./CODE_REVIEW.md) for the complete technical assessment and [claim_denial_model_fixed.py](./claim_denial_model_fixed.py) for the remediated pipeline.

## Repository Structure

```text
.
├── claim_denial_model.py          # Original script under review (baseline with flaws)
├── claim_denial_model_fixed.py    # Leak-free, calibrated pipeline with daily capacity cap
├── tests/
│   └── test_claim_denial_model.py # Unit tests for metrics, leakage prevention, and capacity cap
├── CODE_REVIEW.md                 # Full technical assessment (walkthrough, ranked flaws, fixes)
├── README.md                      # Project overview and usage instructions
├── requirements.txt               # Python dependencies
└── .gitignore                     # Python ignore rules
```

## Quickstart

### 1. Install dependencies
Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

### 2. Run the original baseline script
```bash
python claim_denial_model.py
```

### 3. Run the fixed pipeline
```bash
python claim_denial_model_fixed.py
```

### 4. Run the unit tests
```bash
python -m unittest discover -s tests -v
```

## Key Changes in the Fixed Pipeline

- **Removed post-submission leakage:** Excluded `days_to_payment` from `FEATURES`.
- **Causal patient history:** Computed `patient_denial_rate` strictly from closed claims with `resolution_date < submit_date`, smoothed toward the training-set global prior (`alpha = 5.0`).
- **Chronological, non-overlapping splits:** Sorted closed claims by `service_date` and split into `60%` train / `20%` validation / `20%` holdout test without pre-split oversampling.
- **Fixed evaluation & feature engineering:** Fixed `recall = tp / max(tp + fn, 1)`, added the `missing_auth` interaction (`needs_auth == 1` & `prior_auth == 0`) and `log_billed_amount`, and standardized features in a scikit-learn `Pipeline`.
- **Operational queue policy:** Tuned the decision threshold on the validation split and enforced `REVIEW_CAPACITY_PER_DAY = 150` per day ranked by predicted denial probability.
