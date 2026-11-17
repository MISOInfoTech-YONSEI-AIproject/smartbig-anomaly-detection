import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inference import prepare


class InputTests(unittest.TestCase):
    def payload(self):
        return dict(motion=[.2] * 30, mask=[True] * 30,
                    timestamps=pd.date_range("2026-06-01 12:00", periods=30, freq="min", tz="Asia/Seoul").astype(str).tolist())

    def test_history_excludes_future(self):
        p = self.payload()
        p["history"] = dict(timestamps=[p["timestamps"][0]], motion=[.4], mask=[True], same_patient_and_device=True)
        with self.assertRaisesRegex(ValueError, "before"):
            prepare(p)

    def test_history_uses_actual_sixty_minutes(self):
        p = self.payload()
        p["history"] = dict(timestamps=["2026-06-01T10:59:00+09:00", "2026-06-01T11:00:00+09:00", "2026-06-01T11:59:00+09:00"],
                            motion=[1., .2, .4], mask=[True] * 3, same_patient_and_device=True)
        b, _ = prepare(p)
        np.testing.assert_allclose(b["past"], [[.3, np.std([.2, .4], ddof=1), 2]])

    def test_unverified_history_not_used(self):
        p = self.payload()
        p["history"] = dict(timestamps=["2026-06-01T11:59:00+09:00"], motion=[.4], mask=[True])
        b, _ = prepare(p)
        self.assertEqual(b["past"][0, 2], 0)

    def test_invalid_time_or_observed_value(self):
        for change in ["time", "range", "mask"]:
            p = self.payload()
            if change == "time":
                p["timestamps"][1] = p["timestamps"][0]
            elif change == "range":
                p["motion"][1] = 2
            else:
                p["mask"][1] = "false"
            with self.assertRaises(ValueError):
                prepare(p)

    def test_masked_value_does_not_require_imputation(self):
        p = self.payload()
        p["mask"][3] = False
        p["motion"][3] = None
        b, _ = prepare(p)
        self.assertTrue(np.isnan(b["motion"][0, 3]))
        self.assertFalse(b["mask"][0, 3])


if __name__ == "__main__":
    unittest.main()
