import copy
import json
import unittest
import torch
from inference import CausalMTAD
from inference.engine import ROOT
from tests.fixtures import rows


class InferenceContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.model = CausalMTAD()
        self.rows = list(rows(self.model.features))

    def test_step14_reference_and_windows(self):
        outputs = list(self.model.sequence(self.rows))
        expected = json.loads((ROOT / "tests/step14_reference.json").read_text())
        for ref in expected:
            i = ref["index"]
            actual = outputs[i]
            self.assertEqual(actual["history_minutes"], min(i + 1, 60))
            self.assertEqual(actual["warming_up"], i < 59)
            if ref["score"] is None:
                self.assertIsNone(actual["score"])
                continue
            self.assertAlmostEqual(actual["score"], ref["score"], delta=2e-4)
            for n, val in ref["top"]:
                self.assertAlmostEqual(actual["channel_scores"][n], val, delta=2e-4)

    def test_future_and_single_step_parity(self):
        changed = copy.deepcopy(self.rows)
        for row in changed[62:]:
            row["motion_index"] += 1000
        series = list(self.model.sequence(self.rows))
        engine = CausalMTAD()
        direct = [engine.step(row) for row in changed]
        self.assertEqual(series[:62], direct[:62])
        self.assertNotEqual(series[62:], direct[62:])
        self.assertEqual(series, list(CausalMTAD().sequence(self.rows)))

    def test_zero_mask_and_all_missing(self):
        row = self.rows[0].copy()
        for n in self.model.features:
            row[n + "_mask"] = 0
            row[n] = 12345
        row.update(motion_index=0, motion_index_mask=1)
        first = self.model.step(row)
        self.assertEqual(first["observed_channels"], 1)
        self.assertEqual(first["top_channels"][0]["channel"], "motion_index")
        self.assertEqual(first["missing_rate"], 15 / 16)
        self.assertIsNotNone(first["score"])
        row["timestamp"] = self.rows[1]["timestamp"]
        row["motion_index_mask"] = 0
        held = self.model.step(row)
        self.assertEqual(held["status"], "insufficient_data")
        self.assertIsNone(held["alert"])
        self.assertIsNone(held["score"])
        self.assertEqual(held["top_channels"], [])
        self.assertTrue(all(v is None for v in held["channel_scores"].values()))
        self.assertEqual(held["fall_status"], "unverified")
        self.assertNotIn("notify", held)
        json.dumps(held, allow_nan=False)

    def test_keys_and_reset(self):
        ref = list(self.model.sequence(self.rows[:4]))
        other = CausalMTAD()
        for row, normal in zip(self.rows[:4], ref):
            for field in ["patient_id", "device_id", "sequence_id"]:
                self.assertEqual(other.step(dict(row, **{field: "OTHER"})), normal)
            self.assertEqual(other.step(row), normal)
        other.close_segment("DEMO", "DEMO-A", "S1")
        self.assertEqual(other.step(self.rows[0]), ref[0])

    def test_quality_and_invalid_inputs_do_not_advance(self):
        row = dict(
            self.rows[0], gateway_quality_raw="POOR", gateway_c05=-5, gateway_c05_mask=1
        )
        for invalid in [
            dict(row, gateway_c05_mask=2),
            dict(row, gateway_c05=float("inf")),
            dict(row, presence=2, presence_mask=1),
            dict(row, timestamp="2026-01-01"),
        ]:
            with self.assertRaises(ValueError):
                self.model.step(invalid)
        self.assertIsNone(self.model.step(row)["channel_scores"]["gateway_c05"])
        for invalid in [row, self.rows[3]]:
            with self.assertRaises(ValueError):
                self.model.step(invalid)
        self.assertEqual(self.model.step(self.rows[1])["history_minutes"], 2)

    def test_tenth_observation_and_60_minute_context(self):
        engine = self.model._engine
        j = self.model.features.index("motion_index")
        for i, row in enumerate(self.rows[:62]):
            self.model.step(dict(row, motion_index=float(i), motion_index_mask=1))
            st = next(iter(engine._states.values()))
            if i in [8, 9, 60, 61]:
                center = float(engine.scaler.median[j]) if i < 9 else i / 2
                self.assertAlmostEqual(
                    st["buf_x"][-1][j], (i - center) / engine.scaler.std[j], places=4
                )
        self.assertEqual(len(st["buf_m"]), 60)
        self.assertEqual(len(st["obs_hist"][j]), 62)

    def test_output_contract_and_threshold(self):
        e = CausalMTAD("Val-Best-F1")
        out = e.step(self.rows[0])
        required = "model model_version timestamp status score threshold threshold_policy alert history_minutes observed_channels missing_rate warming_up channel_scores top_channels fall_status".split()
        self.assertEqual(set(out), set(required))
        self.assertEqual(out["threshold"], 10.724281311035156)
        self.assertEqual(out["alert"], out["score"] >= out["threshold"])
        self.assertEqual(set(out["channel_scores"]), set(e.features))
        self.assertEqual(len(out["top_channels"]), 3)
        ordered = [x["score"] for x in out["top_channels"]]
        self.assertEqual(ordered, sorted(ordered, reverse=True))


if __name__ == "__main__":
    unittest.main()
