"""Train and score a claim denial model using information available at submission."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from claim_denial_model import REVIEW_CAPACITY_PER_DAY, SEED, load_claims

FEATURES = [
    "prior_auth",
    "needs_auth",
    "missing_auth",
    "late_filing",
    "log_billed_amount",
    "patient_denial_rate",
]

INITIAL_DENIAL_RATE = 0.10
PATIENT_PRIOR_STRENGTH = 5.0
GLOBAL_PRIOR_STRENGTH = 20.0


def precision_recall(y_true, y_pred):
    """Return precision and recall, including when a denominator is zero."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    return tp / max(tp + fp, 1), tp / max(tp + fn, 1)


def add_features(df):
    """Build claim features using only outcomes resolved before each submission."""
    df = df.copy()
    df["submit_date"] = df["service_date"] + pd.to_timedelta(df["days_to_submit"], unit="D")
    df["resolution_date"] = df["submit_date"] + pd.to_timedelta(df["days_to_payment"], unit="D")

    resolved = df.loc[
        (df["status"] == "closed") & df["denied"].notna() & df["resolution_date"].notna(),
        ["patient_id", "resolution_date", "denied"],
    ].sort_values("resolution_date")
    all_dates = resolved["resolution_date"].to_numpy()
    all_outcomes = resolved["denied"].to_numpy(dtype=float)
    all_denials = np.concatenate(([0.0], np.cumsum(all_outcomes)))

    by_patient = {}
    for patient_id, group in resolved.groupby("patient_id", sort=False):
        outcomes = group["denied"].to_numpy(dtype=float)
        by_patient[patient_id] = (
            group["resolution_date"].to_numpy(),
            np.concatenate(([0.0], np.cumsum(outcomes))),
        )

    rates = np.empty(len(df), dtype=float)
    for row, (patient_id, submit_date) in enumerate(
        zip(df["patient_id"].to_numpy(), df["submit_date"].to_numpy())
    ):
        all_n = int(np.searchsorted(all_dates, submit_date, side="left"))
        all_denied = float(all_denials[all_n])

        patient_history = by_patient.get(patient_id)
        if patient_history is None:
            patient_n = 0
            patient_denied = 0.0
        else:
            patient_dates, patient_denials = patient_history
            patient_n = int(np.searchsorted(patient_dates, submit_date, side="left"))
            patient_denied = float(patient_denials[patient_n])

        # Estimate the baseline from other patients' already resolved claims.
        other_n = all_n - patient_n
        other_denied = all_denied - patient_denied
        global_rate = (
            other_denied + GLOBAL_PRIOR_STRENGTH * INITIAL_DENIAL_RATE
        ) / (other_n + GLOBAL_PRIOR_STRENGTH)

        if patient_n:
            rates[row] = (
                patient_denied + PATIENT_PRIOR_STRENGTH * global_rate
            ) / (patient_n + PATIENT_PRIOR_STRENGTH)
        else:
            rates[row] = global_rate

    df["patient_denial_rate"] = rates
    df["missing_auth"] = ((df["needs_auth"] == 1) & (df["prior_auth"] == 0)).astype(int)
    df["late_filing"] = (df["days_to_submit"] > 90).astype(int)
    df["log_billed_amount"] = np.log1p(df["billed_amount"])
    return df


def _date_cutoffs(date_counts, targets):
    """Choose whole-date boundaries nearest the requested row-count fractions."""
    dates = date_counts.index.to_numpy()
    counts = date_counts.to_numpy()
    cumulative = np.cumsum(counts)
    group_count = len(dates)
    if group_count < 3:
        raise ValueError("At least three distinct submission dates are needed for a time split.")

    first_candidates = np.arange(1, group_count - 1)
    first = int(first_candidates[np.argmin(np.abs(cumulative[first_candidates - 1] - targets[0]))])

    second_candidates = np.arange(first + 1, group_count)
    second = int(second_candidates[np.argmin(np.abs(cumulative[second_candidates - 1] - targets[1]))])
    return dates[first], dates[second]


def split_chronologically(closed_df, train_frac=0.60, val_frac=0.20):
    """Split by submission date and drop labels unresolved at the next period's start."""
    if train_frac <= 0 or val_frac <= 0 or train_frac + val_frac >= 1:
        raise ValueError("train_frac and val_frac must be positive and sum to less than one.")

    ordered = closed_df.sort_values("submit_date").copy()
    date_counts = ordered.groupby("submit_date", sort=True).size()
    train_start_val, val_start_test = _date_cutoffs(
        date_counts, (len(ordered) * train_frac, len(ordered) * (train_frac + val_frac))
    )

    train_window = ordered[ordered["submit_date"] < train_start_val].copy()
    val_window = ordered[
        (ordered["submit_date"] >= train_start_val)
        & (ordered["submit_date"] < val_start_test)
    ].copy()
    test = ordered[ordered["submit_date"] >= val_start_test].copy()

    val_start = val_window["submit_date"].min()
    test_start = test["submit_date"].min()
    train = train_window[train_window["resolution_date"] < val_start].copy()
    val = val_window[val_window["resolution_date"] < test_start].copy()

    if train.empty or val.empty or test.empty:
        raise ValueError("Not enough mature claims remain in one or more time split periods.")
    return train, val, test


def tune_threshold(y_true, probabilities, step=0.01):
    """Choose the validation threshold with the best F1 score."""
    best_threshold, best_f1 = 0.50, -1.0
    for threshold in np.arange(0.05, 0.90, step):
        precision, recall = precision_recall(y_true, (probabilities >= threshold).astype(int))
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        if f1 > best_f1:
            best_threshold, best_f1 = float(threshold), f1
    return best_threshold


def apply_daily_hold_policy(
    pending_df, probabilities, threshold, capacity_per_day=REVIEW_CAPACITY_PER_DAY
):
    """Flag likely denials, ranked by risk, within each claim submission day's capacity."""
    if capacity_per_day < 0:
        raise ValueError("capacity_per_day cannot be negative.")
    if "submit_date" not in pending_df:
        raise ValueError("pending_df must include submit_date to enforce a daily queue limit.")

    scored = pending_df.copy()
    scored["denial_prob"] = probabilities
    scored["expected_denied_usd"] = scored["denial_prob"] * scored["billed_amount"]
    scored["hold"] = 0

    for _, day_claims in scored.groupby("submit_date", sort=True):
        flagged = day_claims[day_claims["denial_prob"] >= threshold].sort_values(
            "denial_prob", ascending=False
        )
        scored.loc[flagged.head(capacity_per_day).index, "hold"] = 1
    return scored


def main():
    df = add_features(load_claims())
    closed = df[df["status"] == "closed"].copy()
    pending = df[df["status"] == "pending"].sort_values("submit_date").reset_index(drop=True)

    train, val, test = split_chronologically(closed)
    print(
        f"Mature claims: train={len(train):,}, validation={len(val):,}, test={len(test):,} "
        f"| pending: {len(pending):,}"
    )

    model = Pipeline([
        ("scale", StandardScaler()),
        ("logistic", LogisticRegression(max_iter=1000, random_state=SEED)),
    ])
    model.fit(train[FEATURES], train["denied"])

    val_prob = model.predict_proba(val[FEATURES])[:, 1]
    threshold = tune_threshold(val["denied"], val_prob)
    test_prob = model.predict_proba(test[FEATURES])[:, 1]
    test_pred = (test_prob >= threshold).astype(int)
    precision, recall = precision_recall(test["denied"], test_pred)

    print("\n=== Time-based holdout ===")
    print(f"ROC AUC   : {roc_auc_score(test['denied'], test_prob):.3f}")
    print(f"PR AUC    : {average_precision_score(test['denied'], test_prob):.3f}")
    print(f"Brier     : {brier_score_loss(test['denied'], test_prob):.4f}")
    print(f"Threshold : {threshold:.2f} (selected on validation)")
    print(f"Precision : {precision:.3f}")
    print(f"Recall    : {recall:.3f}")

    print("\n=== Standardized feature weights ===")
    for name, weight in zip(FEATURES, model.named_steps["logistic"].coef_[0]):
        print(f"  {name:<20} {weight:+.3f}")

    pending_prob = model.predict_proba(pending[FEATURES])[:, 1]
    queue = apply_daily_hold_policy(pending, pending_prob, threshold)
    print("\n=== Pending queue by submission date ===")
    for day, group in queue.groupby("submit_date", sort=True):
        print(
            f"  {day.strftime('%Y-%m-%d')}: held {int(group['hold'].sum()):>3} / "
            f"{len(group):<3} claims"
        )
    print(f"Total held for review: {int(queue['hold'].sum())} of {len(queue)}")


if __name__ == "__main__":
    main()
