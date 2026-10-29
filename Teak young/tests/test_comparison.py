"""의료 의미를 가정하지 않는 가상 시계열 경계·원문 보존 검사."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location('comparison', Path(__file__).resolve().parents[1]/'compare_methods.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def frame(values):
    n = len(values)
    return pd.DataFrame({
        'patient_id_candidate': ['P00001']*n,
        'time_local_candidate': pd.date_range('2026-01-01', periods=n, freq='min'),
        'source_row': np.arange(1, n+1), 'row_key': [f'fake-{i}' for i in range(n)],
        'patient_id_candidate_format_mismatch': False,
        'time_date_order_status': 'syntax_unambiguous_or_unparsed',
        'time_two_digit_year_assumption': False,
        'occupied_candidate': True, 'departure_candidate': False,
        'posture_token': 'SUPINE', 'time_zone_evidence': 'not_stated',
        'immobility_duration': np.arange(n)*60,
        'motion_index': values, 'motion_index_blank_source': pd.isna(values),
        'raw_c04': ['' if pd.isna(v) else str(v) for v in values],
    })


class ComparisonTests(unittest.TestCase):
    def run_frame(self, d):
        return module.interpolate_motion(module.prepare_motion(d))[0]

    def test_linear_uses_time_and_preserves_zero_and_raw(self):
        d = frame([0., np.nan, .8])
        out = self.run_frame(d)
        self.assertAlmostEqual(out.linear_motion_index.iloc[1], .4)
        self.assertEqual(out.hold_motion_index.iloc[1], 0.)
        self.assertEqual(out.linear_motion_index.iloc[0], 0.)
        self.assertEqual(out.raw_c04.iloc[1], '')
        self.assertTrue(np.isnan(d.motion_index.iloc[1]))

    def test_long_gap_not_linearly_filled_and_hold_age_limited(self):
        out = self.run_frame(frame([.2, np.nan, np.nan, np.nan, .8]))
        self.assertTrue(out.linear_motion_index.iloc[1:4].isna().all())
        self.assertEqual(out.hold_motion_index.iloc[2], .2)
        self.assertTrue(np.isnan(out.hold_motion_index.iloc[3]))

    def test_hold_independent_of_future_endpoint(self):
        a = self.run_frame(frame([.2, np.nan, .4]))
        b = self.run_frame(frame([.2, np.nan, .9]))
        self.assertEqual(a.hold_motion_index.iloc[1], b.hold_motion_index.iloc[1])
        self.assertNotEqual(a.linear_motion_index.iloc[1], b.linear_motion_index.iloc[1])

    def test_cross_patient_and_state_boundary_not_filled(self):
        for field, value in [('patient_id_candidate','P00002'), ('occupied_candidate',False),
                             ('departure_candidate',True), ('posture_token','2'),
                             ('time_date_order_status','ambiguous_candidate_MDY')]:
            d = frame([.2, np.nan, .8]); d.loc[1, field] = value
            out = self.run_frame(d)
            self.assertFalse(out.linear_imputed.any(), field)
            self.assertFalse(out.hold_imputed.any(), field)

    def test_duplicate_and_immobility_reset_block_anchors(self):
        d = frame([.2, np.nan, .8]); d.loc[1,'time_local_candidate'] = d.loc[0,'time_local_candidate']
        self.assertFalse(self.run_frame(d).linear_imputed.any())
        d = frame([.2, np.nan, .8]); d.loc[2,'immobility_duration'] = 0
        self.assertFalse(self.run_frame(d).linear_imputed.any())

    def test_unconfirmed_marker_not_imputed(self):
        d = frame([.2, np.nan, .8]); d.loc[1,'motion_index_blank_source'] = False
        d.loc[1,'raw_c04'] = 'NULL'
        out = self.run_frame(d)
        self.assertFalse(out.linear_imputed.any())
        self.assertFalse(out.hold_imputed.any())

    def test_missing_timestamps_not_synthesized(self):
        d = frame([.2, np.nan, .8]); d.loc[1:,'time_local_candidate'] += pd.Timedelta(minutes=1)
        out = self.run_frame(d)
        self.assertEqual(len(out), len(d))
        self.assertFalse(out.linear_imputed.any())

    def test_mask_sample_does_not_hide_anchors(self):
        d = module.prepare_motion(frame([float(i%5)/5 for i in range(40)]))
        chosen = module.validation_cases(d,2,17)
        all_masked = set(np.concatenate(chosen))
        for ids in chosen:
            self.assertNotIn(ids[0]-1, all_masked)
            self.assertNotIn(ids[-1]+1, all_masked)


if __name__ == '__main__':
    unittest.main()
