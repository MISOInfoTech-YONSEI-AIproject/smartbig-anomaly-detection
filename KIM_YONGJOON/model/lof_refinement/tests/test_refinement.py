import copy
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from refinement_core import (SelectedFeatures, Detector, Fusion, configurations, prepare_payload,
                             quality_gate, score_payload, policies, Features)


def batch(n=80):
    rng = np.random.default_rng(31)
    x = rng.uniform(0, .7, (n, 30))
    m = np.ones_like(x, bool)
    m[:, 4] = False
    h = np.tile([.3, .2, 35], (n, 1))
    return dict(motion=x, mask=m, past=h, past30=np.tile([.2, .1, 25], (n, 1)),
                past60_robust=np.tile([.25, .15, 35], (n, 1)))


def payload():
    return dict(motion=[.2] * 30, mask=[True] * 30,
                timestamps=[x.isoformat() for x in pd.date_range("2026-06-01 10:00", periods=30, freq="min", tz="Asia/Seoul")])


class Contracts(unittest.TestCase):
    def test_original_baseline_feature_equivalence(self):
        b = batch()
        old, new = Features("combined").fit(b), SelectedFeatures("full", "mean60").fit(b)
        self.assertEqual(old.names, new.names)
        np.testing.assert_allclose(old.transform(b), new.transform(b), atol=1e-12)

    def test_invalid_placeholder_invariance(self):
        b = batch()
        model = Detector(configurations()[0]).fit(b)
        altered = {**b, "motion": b["motion"].copy()}
        altered["motion"][~b["mask"]] = 1e12
        np.testing.assert_allclose(model.score(b), model.score(altered), atol=1e-12)

    def test_observed_zero_is_retained(self):
        p = payload(); p["motion"] = [0.] * 30
        b, _ = prepare_payload(p)
        self.assertTrue(quality_gate(b["motion"], b["mask"])[0])
        self.assertEqual(b["mask"].sum(), 30)

    def test_consecutive_missing_requires_abstention(self):
        p = payload(); p["mask"][4:7] = [False] * 3
        result = score_payload(dict(thresholds={"alarm_05": 1.}, model=None), p, "alarm_05")
        self.assertEqual(result["status"], "insufficient_data")
        self.assertIsNone(result["review_required"])
        self.assertIsNone(result["anomaly_score"])

    def test_too_few_observations_requires_abstention(self):
        p = payload(); p["mask"][::4] = [False] * 8
        result = score_payload(dict(thresholds={"alarm_05": 1.}, model=None), p, "alarm_05")
        self.assertEqual(result["status"], "insufficient_data")

    def test_future_history_rejected(self):
        p = payload(); p["history"] = dict(timestamps=[p["timestamps"][0]], motion=[.2], mask=[True], same_patient_and_device=True)
        with self.assertRaises(ValueError): prepare_payload(p)

    def test_history_uses_minutes_not_rows(self):
        p = payload()
        times = pd.date_range("2026-06-01 08:00", periods=60, freq="2min", tz="Asia/Seoul")
        p["history"] = dict(timestamps=[x.isoformat() for x in times], motion=[.2] * 60, mask=[True] * 60, same_patient_and_device=True)
        b, _ = prepare_payload(p)
        self.assertEqual(b["past"][0, 2], 30)
        self.assertEqual(b["past30"][0, 2], 15)

    def test_unknown_device_does_not_use_history(self):
        p = payload()
        p["history"] = dict(timestamps=["2026-06-01T09:59:00+09:00"], motion=[.3], mask=[True], same_patient_and_device=False)
        b, _ = prepare_payload(p)
        self.assertEqual(b["past"][0, 2], 0)

    def test_invalid_time_and_numeric_inputs(self):
        for case in ["duplicate", "gap", "timezone", "range", "mask"]:
            p = payload()
            if case == "duplicate": p["timestamps"][1] = p["timestamps"][0]
            if case == "gap": p["timestamps"][-1] = "2026-06-01T10:30:00+09:00"
            if case == "timezone": p["timestamps"][0] = "2026-06-01T10:00:00"
            if case == "range": p["motion"][0] = 1.1
            if case == "mask": p["mask"][0] = 1
            with self.subTest(case=case), self.assertRaises(ValueError): prepare_payload(p)

    def test_insufficient_history_uses_train_fallback(self):
        b = batch(); p = SelectedFeatures("small", "mean30").fit(b)
        a = {**b, "past30": np.tile([500., 900., 23.], (80, 1))}
        c = {**b, "past30": np.tile([np.nan, np.nan, 0.], (80, 1))}
        np.testing.assert_allclose(p.transform(a), p.transform(c))

    def test_robust_constant_history_finite(self):
        b = batch(); b["past60_robust"][:, :2] = 0
        p = SelectedFeatures("small", "robust60").fit(b)
        self.assertTrue(np.isfinite(p.transform(b)).all())

    def test_scaling_is_not_refit_at_inference(self):
        b = batch(); p = SelectedFeatures("small", "mean60").fit(b)
        before = p.center.copy()
        p.transform({**b, "motion": np.ones_like(b["motion"])})
        np.testing.assert_array_equal(before, p.center)

    def test_fusion_recalibration_controls_combined_alerts(self):
        rng = np.random.default_rng(41)
        raw = np.exp(rng.normal(size=(2, 200)))
        f = Fusion(None, None, "max").fit_calibration(raw)
        original = f.combine(raw)
        scores = np.r_[original, original + .5]
        meta = pd.DataFrame(dict(paired_transformation_type=np.tile(np.repeat(["isolated_spike", "level_shift"], 100), 2),
                                 evaluation_role=["primary"] * 400))
        y = np.r_[np.zeros(200), np.ones(200)]
        cutoffs = policies(meta, y, scores, original)
        for rate in [.01, .05, .10, .20]:
            cut = cutoffs[f"alarm_{int(rate*100):02d}"]
            self.assertLessEqual((original >= cut).mean(), rate)
            for ix in [slice(0, 100), slice(100, 200)]:
                self.assertLessEqual((original[ix] >= cut).mean(), rate)

    def test_fusion_batch_independence(self):
        raw = np.array([[1., 1.1, 1.3], [1., 1.2, 1.5]])
        f = Fusion(None, None, "max", .5).fit_calibration(raw)
        np.testing.assert_allclose(f.combine(raw), np.r_[f.combine(raw[:, :1]), f.combine(raw[:, 1:])])

    def test_declared_search_is_fixed_and_unique(self):
        rows = configurations()
        self.assertEqual(len(rows), 96)
        self.assertEqual(len({r["id"] for r in rows}), 96)


if __name__ == "__main__":
    unittest.main()
