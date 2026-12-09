# Claim Denial Risk Model

A small synthetic example of scoring claims for denial risk. It includes an intentionally flawed baseline, a time-aware version, tests, and a code review.

## Run it

Requires Python 3.10 or newer.

```bash
pip install -r requirements.txt
python claim_denial_model.py
python claim_denial_model_fixed.py
python -m unittest discover -s tests -v
```

`claim_denial_model.py` is kept as the original baseline for comparison. Use `claim_denial_model_fixed.py` for the corrected example.

## What changed

- The model scores at claim submission. It uses authorization status, filing delay, billed amount, and denial history available by then. It does not use `days_to_payment` or the claim's own denial outcome.
- Patient history only uses outcomes resolved before the claim's submission date. The smoothed baseline only uses earlier resolved outcomes from other patients; its starting prior is 10%.
- Splits are grouped by submission date. Training claims must have resolved before validation starts, and validation claims must have resolved before the test period starts.
- The threshold is chosen on validation data. The test set is held back for reporting.
- The review queue ranks claims by predicted denial probability and limits holds to 150 per submission date.

## Example run

With the bundled random seed, the corrected script keeps 5,370 training claims, 1,345 validation claims, and 1,992 test claims after removing labels that were not yet resolved at each cutoff. Its synthetic holdout results are ROC AUC 0.631, PR AUC 0.299, Brier score 0.1010, precision 0.385, and recall 0.262. It flags 39 of 500 synthetic pending claims.

These numbers describe the generated data only. A Brier score alone does not establish that probabilities are calibrated, and the pending outcomes are hidden by the generator, so the pending queue has no measured precision or recall here.

## Before using real claims

Confirm that submission, authorization, and outcome-resolution timestamps mean the same thing in the source system. Replace the example 10% starting prior with a value approved for the target population, then evaluate on a later period of real, mature claims. Review whether the queue should rank by denial probability or by expected dollars before using it operationally.
