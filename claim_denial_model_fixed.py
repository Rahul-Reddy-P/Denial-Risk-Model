"""Fixed claim denial risk prediction pipeline without leakage or metric bugs."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from claim_denial_model import REVIEW_CAPACITY_PER_DAY, SEED, load_claims

# Only features known BEFORE claim submission are allowed (excludes days_to_payment).
FEATURES = [
    "prior_auth",
    "needs_auth",
    "missing_auth",
    "late_filing",
    "log_billed_amount",
    "patient_denial_rate",
]

PRIOR_SMOOTHING = 5.0


def precision_recall(y_true, y_pred):
    """Compute binary precision and recall with zero-division guards."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return precision, recall


def add_features(df, train_end_date, smoothing=PRIOR_SMOOTHING):
    """Engineer pre-submission features with strictly causal patient denial history."""
    df = df.copy()
    df["submit_date"] = df["service_date"] + pd.to_timedelta(df["days_to_submit"], unit="D")
    df["resolution_date"] = df["submit_date"] + pd.to_timedelta(df["days_to_payment"], unit="D")

    # Compute baseline denial rate strictly from the training split.
    train_closed = df[(df["status"] == "closed") & (df["service_date"] <= train_end_date)]
    global_prior = float(train_closed["denied"].mean()) if len(train_closed) else 0.0

    # Index resolved claims by patient sorted by resolution_date to prevent lookahead leakage.
    resolved = df.loc[
        (df["status"] == "closed") & df["denied"].notna() & df["resolution_date"].notna(),
        ["patient_id", "resolution_date", "denied"],
    ].sort_values("resolution_date")

    resolved_by_patient = {
        pid: (grp["resolution_date"].to_numpy(), grp["denied"].to_numpy())
        for pid, grp in resolved.groupby("patient_id")
    }

    rates = np.full(len(df), global_prior, dtype=float)
    for i, (pid, submit_dt) in enumerate(zip(df["patient_id"].to_numpy(), df["submit_date"].to_numpy())):
        history = resolved_by_patient.get(pid)
        if history is None:
            continue
        res_dates, outcomes = history
        prior_n = int(np.searchsorted(res_dates, submit_dt, side="left"))
        if prior_n > 0:
            prior_denials = float(outcomes[:prior_n].sum())
            rates[i] = (prior_denials + smoothing * global_prior) / (prior_n + smoothing)

    df["patient_denial_rate"] = rates
    df["missing_auth"] = ((df["needs_auth"] == 1) & (df["prior_auth"] == 0)).astype(int)
    df["late_filing"] = (df["days_to_submit"] > 90).astype(int)
    df["log_billed_amount"] = np.log1p(df["billed_amount"])
    return df


def split_chronologically(closed_df, train_frac=0.60, val_frac=0.20):
    """Sort closed claims by service_date and split into train, validation, and test sets."""
    ordered = closed_df.sort_values("service_date").reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return ordered.iloc[:train_end].copy(), ordered.iloc[train_end:val_end].copy(), ordered.iloc[val_end:].copy()


def tune_threshold(y_true, probs, step=0.01):
    """Select the probability threshold maximizing F1 on the validation set."""
    best_threshold, best_f1 = 0.50, -1.0
    for t in np.arange(0.05, 0.90, step):
        p, r = precision_recall(y_true, (probs >= t).astype(int))
        f1 = 2 * p * r / max(p + r, 1e-9)
        if f1 > best_f1:
            best_threshold, best_f1 = float(t), float(f1)
    return best_threshold


def apply_daily_hold_policy(pending_df, probs, threshold, capacity_per_day=REVIEW_CAPACITY_PER_DAY):
    """Hold high-risk pending claims above threshold, capped at daily review capacity."""
    scored = pending_df.copy()
    scored["denial_prob"] = probs
    scored["expected_denied_usd"] = scored["denial_prob"] * scored["billed_amount"]
    scored["hold"] = 0

    for _, idx in scored.groupby("service_date").groups.items():
        day_candidates = scored.loc[idx]
        flagged = day_candidates[day_candidates["denial_prob"] >= threshold].sort_values(
            "denial_prob", ascending=False
        )
        scored.loc[flagged.head(capacity_per_day).index, "hold"] = 1

    return scored


def main():
    raw = load_claims()
    closed_raw = raw[raw["status"] == "closed"].sort_values("service_date").reset_index(drop=True)
    train_end_date = closed_raw.iloc[int(len(closed_raw) * 0.60) - 1]["service_date"]

    df = add_features(raw, train_end_date=train_end_date)
    closed = df[df["status"] == "closed"].copy()
    pending = df[df["status"] == "pending"].sort_values("service_date").reset_index(drop=True)

    train, val, test = split_chronologically(closed)
    print(
        f"Closed claims: {len(closed):,} (train={len(train):,}, val={len(val):,}, test={len(test):,}) "
        f"| Pending: {len(pending)} | Train denial rate: {train['denied'].mean():.1%}"
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
    ])
    pipeline.fit(train[FEATURES], train["denied"])

    val_prob = pipeline.predict_proba(val[FEATURES])[:, 1]
    threshold = tune_threshold(val["denied"], val_prob)

    test_prob = pipeline.predict_proba(test[FEATURES])[:, 1]
    test_pred = (test_prob >= threshold).astype(int)
    p, r = precision_recall(test["denied"], test_pred)

    print("\n=== Chronological Holdout Test (newest 20% of closed claims) ===")
    print(f"ROC AUC   : {roc_auc_score(test['denied'], test_prob):.3f}")
    print(f"PR AUC    : {average_precision_score(test['denied'], test_prob):.3f}")
    print(f"Brier     : {brier_score_loss(test['denied'], test_prob):.4f}")
    print(f"Threshold : {threshold:.2f} (tuned on validation)")
    print(f"Precision : {p:.3f}")
    print(f"Recall    : {r:.3f}")

    print("\n=== Standardized Feature Weights ===")
    for name, w in zip(FEATURES, pipeline.named_steps["clf"].coef_[0]):
        print(f"  {name:<20} {w:+.3f}")

    pending_prob = pipeline.predict_proba(pending[FEATURES])[:, 1]
    scored_pending = apply_daily_hold_policy(pending, pending_prob, threshold)

    print("\n=== Pending Claims Daily Queue (capacity <= 150/day) ===")
    for day, grp in scored_pending.groupby("service_date"):
        print(
            f"  {day.strftime('%Y-%m-%d')}: held {int(grp['hold'].sum()):>3} / {len(grp):<3} claims "
            f"(mean p={grp['denial_prob'].mean():.3f})"
        )
    print(f"Total held for review: {int(scored_pending['hold'].sum())} of {len(scored_pending)}")


if __name__ == "__main__":
    main()
