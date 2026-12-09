"""Unit tests verifying leak-free features, metrics, splits, and daily capacity enforcement."""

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


class TestClaimDenialModelFixed(unittest.TestCase):
    def test_precision_recall_distinct_and_exact(self):
        y_true = np.array([1, 1, 1, 0, 0])
        y_pred = np.array([1, 0, 0, 1, 0])
        # tp=1, fp=1, fn=2 -> precision=0.5, recall=1/3
        p, r = precision_recall(y_true, y_pred)
        self.assertAlmostEqual(p, 0.5)
        self.assertAlmostEqual(r, 1 / 3)

    def test_no_post_submission_leakage_in_features(self):
        self.assertNotIn("days_to_payment", FEATURES)
        self.assertNotIn("denied", FEATURES)
        self.assertNotIn("resolution_date", FEATURES)
        self.assertIn("missing_auth", FEATURES)

    def test_chronological_split_has_no_overlap_and_is_ordered(self):
        raw = load_claims()
        closed = raw[raw["status"] == "closed"].copy()
        train, val, test = split_chronologically(closed)

        train_ids = set(train["claim_id"])
        val_ids = set(val["claim_id"])
        test_ids = set(test["claim_id"])

        self.assertEqual(len(train_ids & val_ids), 0)
        self.assertEqual(len(train_ids & test_ids), 0)
        self.assertEqual(len(val_ids & test_ids), 0)
        self.assertEqual(len(train) + len(val) + len(test), len(closed))
        self.assertLessEqual(train["service_date"].max(), val["service_date"].min())
        self.assertLessEqual(val["service_date"].max(), test["service_date"].min())

    def test_patient_denial_rate_has_no_self_or_future_leakage(self):
        raw = load_claims(n_closed=200, n_pending=20, n_patients=20)
        closed = raw[raw["status"] == "closed"].sort_values("service_date")
        train_end = closed.iloc[100]["service_date"]

        base = add_features(raw, train_end_date=train_end)

        # Flip the outcome of the very last closed claim; earlier claims must stay identical,
        # and the flipped claim's own feature must stay identical.
        mutated = raw.copy()
        last_closed_idx = closed.index[-1]
        mutated.loc[last_closed_idx, "denied"] = 1.0 - mutated.loc[last_closed_idx, "denied"]
        after = add_features(mutated, train_end_date=train_end)

        self.assertAlmostEqual(
            base.loc[last_closed_idx, "patient_denial_rate"],
            after.loc[last_closed_idx, "patient_denial_rate"],
        )
        # All closed claims with submit_date <= mutated claim's resolution_date remain unchanged
        mut_res = (
            mutated.loc[last_closed_idx, "service_date"]
            + pd.Timedelta(days=int(mutated.loc[last_closed_idx, "days_to_submit"]))
            + pd.Timedelta(days=int(mutated.loc[last_closed_idx, "days_to_payment"]))
        )
        earlier_mask = (base["service_date"] + pd.to_timedelta(base["days_to_submit"], unit="D")) <= mut_res
        pd.testing.assert_series_equal(
            base.loc[earlier_mask, "patient_denial_rate"],
            after.loc[earlier_mask, "patient_denial_rate"],
        )

    def test_daily_hold_policy_enforces_capacity_and_ranks_highest_risk(self):
        n = 200
        pending = pd.DataFrame({
            "claim_id": [f"P{i:03d}" for i in range(n)],
            "service_date": [pd.Timestamp("2025-07-01")] * n,
            "billed_amount": np.full(n, 500.0),
        })
        probs = np.linspace(0.05, 0.95, n)
        scored = apply_daily_hold_policy(pending, probs, threshold=0.10, capacity_per_day=150)

        self.assertEqual(int(scored["hold"].sum()), 150)
        held_min = scored.loc[scored["hold"] == 1, "denial_prob"].min()
        released_max = scored.loc[scored["hold"] == 0, "denial_prob"].max()
        self.assertGreater(held_min, released_max)


if __name__ == "__main__":
    unittest.main()
