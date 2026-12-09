# Claim Denial Model Review

## Verdict

The original script is not suitable for evaluating or scoring claims. It leaks outcomes into its features, duplicates claims across the train/test split, reports an incorrect recall value, and ignores the review-capacity setting.

The corrected script fixes those issues for the bundled synthetic data. Its results are a modeling example, not evidence of performance on a billing system.

## Problems in the original

1. **The patient denial rate contains the answer.** It averages `denied` across every claim for a patient before splitting, so each closed claim can see its own outcome and later outcomes.
2. **`days_to_payment` is only known after adjudication.** It is strongly related to the generated denial outcome and is unavailable when scoring an open claim.
3. **Oversampling happens before the split.** Copies of denied claims can land in both training and test data. The following `sort_values` call is discarded, so the split is not chronological either.
4. **Recall is calculated with the precision denominator.** The original helper divides true positives by `tp + fp` for both metrics.
5. **The test set selects its own threshold.** This makes the reported test results optimistic. The 150-claim capacity constant is also unused when pending claims are flagged.

## Changes in the corrected script

- Features are built for the claim's submission time. Patient history includes only outcomes resolved strictly before that time. The global smoothing rate also uses only earlier resolved outcomes from other patients, with a configurable 10% starting prior.
- Data is split by whole submission dates. Training labels must have resolved before validation begins, and validation labels must have resolved before the test period begins. This prevents same-day overlap and excludes labels that were not available at the next cutoff.
- The model trains on the natural class balance. It selects an F1 threshold on validation data, then reports holdout metrics once. It does not claim that the probabilities are calibrated.
- The pending queue ranks claims by denial probability and applies the 150-claim limit per submission date. The generated pending rows have submission dates spread beyond their service dates because the synthetic generator assigns filing delays.
- The tests cover distinct precision/recall calculations, causal history, mature time splits, excluded outcome fields, and the per-day queue limit.

## Reproduced results

The original script prints ROC AUC **0.917** and precision **0.928**. Its printed recall is also 0.928 because of the formula error; that value is not a valid recall result.

The corrected script currently reports:

| Measure | Result |
| --- | ---: |
| Mature training / validation / test claims | 5,370 / 1,345 / 1,992 |
| ROC AUC | 0.631 |
| PR AUC | 0.299 |
| Brier score | 0.1010 |
| Validation-selected threshold | 0.12 |
| Precision / recall | 0.385 / 0.262 |
| Pending claims held | 39 / 500 |

These results were produced by running both scripts and the unit tests with the bundled seed. They are specific to the synthetic generator. `load_claims()` masks pending outcomes, so the repository cannot substantiate pending-claim precision, recall, or AUC; no such figures are reported here. The Brier score is useful as a probability error measure, but by itself it does not prove calibration.

## Before production use

- Confirm that submission time and `days_to_payment` map to the actual claim lifecycle timestamps. The feature history assumes `days_to_payment` starts at submission and that a claim is resolved only after that duration.
- Set the starting denial prior from an approved source for the target population.
- Re-run the evaluation on real claims with mature outcomes and check performance across time, payer, service type, and relevant patient groups.
- Have billing operations confirm that submission date is the right day for the review-capacity limit and decide whether to rank by denial probability or expected dollars.
