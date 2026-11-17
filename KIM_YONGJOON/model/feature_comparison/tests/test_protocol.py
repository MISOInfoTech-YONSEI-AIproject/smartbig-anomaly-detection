import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from core import Features, Reconstructor, conservative_threshold, evaluation, motion_features, policies, quality_gate


class ProtocolTests(unittest.TestCase):
    def batch(self):
        rng = np.random.default_rng(17)
        x = rng.uniform(0, 1, (80, 30))
        return {"motion": x, "mask": np.ones_like(x, bool),
                "past": np.column_stack([np.full(80, .4), np.full(80, .2), np.full(80, 60)])}

    def test_missing_is_not_zero(self):
        b = self.batch()
        b["motion"][0] = 0
        b["mask"][0, :6] = False
        f = motion_features(b["motion"], b["mask"], .9)
        self.assertEqual(f.zero_fraction.iloc[0], 1)
        self.assertAlmostEqual(f.zero_run_fraction.iloc[0], 24 / 30)
        self.assertFalse(quality_gate(b["motion"], b["mask"])[0])

    def test_missing_breaks_difference(self):
        x = np.array([[0., 9., 1.] + [1.] * 27])
        mask = np.ones_like(x, bool)
        mask[:, 1] = False
        f = motion_features(x, mask, .9)
        self.assertEqual(f.delta_abs_max.iloc[0], 0)

    def test_feature_counts_and_train_only_scaling(self):
        b = self.batch()
        for name, n in [("base", 16), ("personal", 20), ("trend", 24), ("persistence", 24), ("combined", 28)]:
            p = Features(name).fit(b)
            self.assertEqual(len(p.names), n)
            old = p.center.copy()
            changed = {**b, "motion": b["motion"] + 100}
            self.assertTrue(np.isfinite(p.transform(changed)).all())
            np.testing.assert_array_equal(old, p.center)

    def test_masked_targets_do_not_enter_network(self):
        torch.manual_seed(7)
        model = Reconstructor(True).eval()
        x = torch.rand(4, 30)
        observed = torch.ones_like(x, dtype=torch.bool)
        observed[:, 6:12] = False
        context = torch.rand(4, 3)
        changed = x.clone()
        changed[:, 6:12] = 10000
        with torch.no_grad():
            torch.testing.assert_close(model(x, observed, context), model(changed, observed, context))

    def test_conservative_threshold_with_ties(self):
        for n in [1, 20, 144, 865]:
            scores = np.arange(n) % 7
            for alpha in [.01, .05, .1, .2]:
                self.assertLessEqual(np.mean(scores >= conservative_threshold(scores, alpha)), alpha)

    def test_float32_boundary_does_not_reinclude_cutoff(self):
        scores = np.arange(200, dtype=np.float32) / 200
        y = np.tile([0, 1], 100)
        meta = pd.DataFrame({"evaluation_role": ["primary"] * 200,
                             "paired_transformation_type": ["isolated_spike"] * 100 + ["level_shift"] * 100})
        threshold = conservative_threshold(scores[y == 0], .05)
        row = evaluation(meta, y, scores, {"alarm_05": threshold})
        self.assertLessEqual(row.loc[row.type.eq("primary"), "background_alarm_rate"].iloc[0], .05)

    def test_unknown_history_uses_train_baseline(self):
        b = self.batch()
        p = Features("personal").fit(b)
        b["past"] = np.full((80, 3), np.nan)
        f = p.frame(b)
        np.testing.assert_allclose(f.mean_relative_to_past, (f.motion_mean - p.global_mean) / p.global_std)
        self.assertTrue(np.isfinite(p.transform(b)).all())

    def test_compact_features_fit_on_train(self):
        b = self.batch()
        p = Features("compact").fit(b)
        names = p.names.copy()
        self.assertLessEqual(len(names), 28)
        self.assertGreater(len(names), 0)
        p.transform({**b, "motion": np.zeros_like(b["motion"])})
        self.assertEqual(p.names, names)


if __name__ == "__main__":
    unittest.main()
