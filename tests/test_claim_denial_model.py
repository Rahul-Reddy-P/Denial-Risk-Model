"""Checks for the model's time-aware features, evaluation, and review queue."""

import unittest

import numpy as np
import pandas as pd

from claim_denial_model import load_claims
from claim_denial_model_fixed import (
    FEATURES,
    add_features,
    apply_daily_hold_policy,
    precision_recall,
    split_chronologically,
)


class TestClaimDenialModel(unittest.TestCase):
    def test_precision_and_recall_use_different_denominators(self):
        y_true = np.array([1, 1, 1, 0, 0])
        y_pred = np.array([1, 0, 0, 1, 0])
        precision, recall = precision_recall(y_true, y_pred)
        self.assertAlmostEqual(precision, 0.5)
        self.assertAlmostEqual(recall, 1 / 3)

    def test_model_features_exclude_outcomes(self):
        self.assertNotIn("days_to_payment", FEATURES)
        self.assertNotIn("denied", FEATURES)
        self.assertNotIn("resolution_date", FEATURES)
        self.assertIn("missing_auth", FEATURES)

    def test_history_changes_only_after_an_outcome_resolves(self):
        claims = pd.DataFrame({
            "claim_id": ["A", "B", "C", "D"],
            "patient_id": [1, 2, 1, 1],
            "service_date": pd.to_datetime(["2025-01-01", "2025-01-05", "2025-01-10", "2025-01-15"]),
            "days_to_submit": [0, 0, 0, 0],
            "days_to_payment": [1, 1, 1, 1],
            "status": ["closed"] * 4,
            "denied": [1.0, 0.0, 0.0, 0.0],
            "needs_auth": [0, 0, 1, 1],
            "prior_auth": [0, 0, 0, 1],
            "billed_amount": [100.0, 200.0, 300.0, 400.0],
        })
        before = add_features(claims)

        changed = claims.copy()
        changed.loc[2, "denied"] = 1.0
        after = add_features(changed)

        # The changed claim resolves on Jan 11, so it cannot affect claims A-C.
        np.testing.assert_allclose(
            before.loc[:2, "patient_denial_rate"],
            after.loc[:2, "patient_denial_rate"],
        )
        # It is available to D, submitted on Jan 15.
        self.assertNotAlmostEqual(
            before.loc[3, "patient_denial_rate"],
            after.loc[3, "patient_denial_rate"],
        )

    def test_time_split_keeps_submission_dates_together_and_mature_labels(self):
        raw = load_claims()
        featured = add_features(raw)
        closed = featured[featured["status"] == "closed"].copy()
        train, val, test = split_chronologically(closed)

        train_ids, val_ids, test_ids = map(
            lambda frame: set(frame["claim_id"]), (train, val, test)
        )
        self.assertFalse(train_ids & val_ids)
        self.assertFalse(train_ids & test_ids)
        self.assertFalse(val_ids & test_ids)
        self.assertLess(train["submit_date"].max(), val["submit_date"].min())
        self.assertLess(val["submit_date"].max(), test["submit_date"].min())
        self.assertLess(train["resolution_date"].max(), val["submit_date"].min())
        self.assertLess(val["resolution_date"].max(), test["submit_date"].min())

    def test_queue_limit_is_per_submission_day_and_keeps_highest_risk(self):
        per_day = 200
        n = per_day * 2
        pending = pd.DataFrame({
            "claim_id": [f"P{i:03d}" for i in range(n)],
            "submit_date": [pd.Timestamp("2025-07-01")] * per_day
            + [pd.Timestamp("2025-07-02")] * per_day,
            "billed_amount": np.full(n, 500.0),
        })
        probabilities = np.tile(np.linspace(0.05, 0.95, per_day), 2)
        queue = apply_daily_hold_policy(pending, probabilities, threshold=0.10, capacity_per_day=150)

        self.assertEqual(int(queue["hold"].sum()), 300)
        for _, group in queue.groupby("submit_date"):
            self.assertEqual(int(group["hold"].sum()), 150)
            held_min = group.loc[group["hold"] == 1, "denial_prob"].min()
            released_max = group.loc[group["hold"] == 0, "denial_prob"].max()
            self.assertGreater(held_min, released_max)


if __name__ == "__main__":
    unittest.main()
