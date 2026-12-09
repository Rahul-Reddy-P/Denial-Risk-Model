# Claim Denial Risk Model

Code review and fixed pipeline for the medical billing claim denial model assessment.

## Why the baseline is not ready for production

The original `claim_denial_model.py` prints `0.917` ROC AUC and `0.928` precision/recall, but almost all of that comes from data leakage and bugs in the evaluation code:
- `patient_denial_rate` averages `denied` over the whole dataset before splitting, leaking each claim's own label and future claims.
- `days_to_payment` is only known after a payer responds (~37 days on average for closed claims), but gets zero-filled on pending claims.
- `balance(closed)` oversamples denied rows before the 80/20 split, putting 904 unique test `claim_id`s into training too, and `data.sort_values("service_date")` is never assigned.
- `precision_recall()` divides recall by `tp + fp` instead of `tp + fn`, so `Recall` is a duplicate of `Precision`.
- `REVIEW_CAPACITY_PER_DAY = 150` is never used, and `missing_auth` (`needs_auth == 1` & `prior_auth == 0`) is missing as an interaction term.

When tested on the 500 pending claims without post-outcome fields, the original model gets `0.638` ROC AUC and `0.250` recall (holding 41 claims and missing 75% of denials).

See [CODE_REVIEW.md](./CODE_REVIEW.md) for the full write-up and [claim_denial_model_fixed.py](./claim_denial_model_fixed.py) for the fixed version.

## Files

- `claim_denial_model.py`: original baseline script under review
- `claim_denial_model_fixed.py`: leak-free pipeline with causal patient history, chronological 60/20/20 split, fixed metrics, `missing_auth` feature, feature scaling, and daily 150-claim cap
- `tests/test_claim_denial_model.py`: unit tests covering metrics, feature leakage, split isolation, and capacity enforcement
- `CODE_REVIEW.md`: full assessment and benchmark comparison
- `requirements.txt`: Python dependencies (`numpy`, `pandas`, `scikit-learn`)

## Running locally

Requires Python 3.10+.

```bash
pip install -r requirements.txt
python claim_denial_model.py
python claim_denial_model_fixed.py
python -m unittest discover -s tests -v
```
