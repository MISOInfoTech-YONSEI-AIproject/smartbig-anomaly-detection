import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import motion_features, longest_run, quality_gate, FeatureProcessor
from metrics import conservative_threshold
from models import RawReconstructor
import torch


class FeatureTests(unittest.TestCase):
    def test_missing_is_not_zero_motion(self):
        x = np.array([[0., 0., .2, .4, 0.]])
        mask = np.array([[True, False, True, True, True]])
        f = motion_features(x, mask, .3, "distribution")
        self.assertAlmostEqual(f.motion_mean[0], .15)
        self.assertAlmostEqual(f.zero_fraction[0], .5)

    def test_missing_breaks_zero_run(self):
        x = np.zeros((1, 30))
        mask = np.ones_like(x, bool)
        mask[:, 10:15] = False
        f = motion_features(x, mask, .3)
        self.assertAlmostEqual(f.zero_run_fraction[0], .5)

    def test_delta_does_not_bridge_missing(self):
        x = np.zeros((1, 30))
        x[:, 15:] = 1
        mask = np.ones_like(x, bool)
        mask[:, 14:16] = False
        f = motion_features(x, mask, .3)
        self.assertEqual(f.delta_abs_max[0], 0)

    def test_quality_gate_boundary(self):
        x = np.zeros((3, 30))
        m = np.ones_like(x, bool)
        m[0, [0, 5, 10, 15, 20, 25]] = False
        m[1, :3] = False
        m[2, [0, 4, 8, 12, 16, 20, 24]] = False
        np.testing.assert_array_equal(quality_gate(x, m), [True, False, False])

    def test_all_missing_stays_unknown(self):
        x = np.zeros((1, 30))
        m = np.zeros_like(x, bool)
        self.assertFalse(quality_gate(x, m)[0])
        self.assertTrue(motion_features(x, m, .5).isna().all().all())

    def test_threshold_ties_respect_budget(self):
        for scores in [np.zeros(40), np.arange(40), np.r_[np.zeros(35), np.ones(5)]]:
            threshold = conservative_threshold(scores, .05)
            self.assertLessEqual(np.mean(scores >= threshold), .05)

    def test_hidden_value_cannot_reach_network_input(self):
        for arch in ["masked_conv", "masked_mlp"]:
            torch.manual_seed(7)
            model = RawReconstructor(arch).eval()
            x = torch.zeros((1, 30))
            m = torch.ones_like(x, dtype=torch.bool)
            m[:, 10] = False
            first = model(x, m)
            x[:, 10] = 9999
            torch.testing.assert_close(first, model(x, m))

    def test_fit_statistics_unchanged_by_scoring(self):
        train = {"motion": np.tile(np.arange(30)/30, (10, 1)), "mask": np.ones((10, 30), bool)}
        proc = FeatureProcessor().fit(train)
        before = proc.median.copy()
        proc.transform({"motion": train["motion"]+99, "mask": train["mask"]})
        np.testing.assert_array_equal(proc.median, before)


if __name__ == "__main__":
    unittest.main()
