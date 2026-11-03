import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from pipeline import align_table, process_signals, make_windows, fit_scaler, feature_frame
from quality_audit import require_patient_disjoint
from load_inputs import load_inputs


class ConflictPolicies(unittest.TestCase):
    def motion(self, values=(0., 0.), posture=('SUPINE', 'PRONE'), times=None):
        return pd.DataFrame({'_row_id': ['motion:1', 'motion:2'], '_source_row': [1, 2],
            'NO': ['1', '2'], '환자번호': ['P0', 'P0'],
            '측정일시': pd.to_datetime(times or ['2026-01-01', '2026-01-01'], format='mixed').tz_localize('Asia/Seoul'),
            '움직임지수': values, '자세': posture, '재실': ['1', '1'], '이탈': ['0', '0'], '부동시간': [0., 0.]})

    def aligned(self, d, name='motion'):
        return align_table(d, name, {'grid_seconds': 60, 'duplicate_policy': 'field_mask'})[0]

    def test_equal_zero_retained_state_masked(self):
        a = self.aligned(self.motion())
        self.assertEqual(a['움직임지수'].iloc[0], 0.)
        self.assertTrue(a['자세'].isna().all())
        self.assertTrue(a.conflict.all())
        self.assertFalse(a['masked__움직임지수'].any())
        self.assertTrue(a['conflict__자세'].all())

    def test_missing_and_value_disagree(self):
        a = self.aligned(self.motion((np.nan, 0.)))
        self.assertTrue(a['움직임지수'].isna().all())
        self.assertTrue(a['conflict__움직임지수'].all())

    def test_unanimous_missing_never_imputed(self):
        a = self.aligned(self.motion((np.nan, np.nan)))
        self.assertTrue(a['움직임지수'].isna().all())
        self.assertFalse(a['conflict__움직임지수'].any())

    def test_no_majority_vote_and_order_independent(self):
        d = self.motion((1., 2.)); d = pd.concat([d, d.iloc[[0]]], ignore_index=True)
        for seed in range(4):
            a = self.aligned(d.sample(frac=1, random_state=seed))
            self.assertTrue(a['움직임지수'].isna().all())
            self.assertEqual(a.source_rows.iloc[0], 3)

    def test_different_measurement_times_not_consensus(self):
        a = self.aligned(self.motion(times=['2026-01-01 00:00:05', '2026-01-01 00:00:10']))
        self.assertTrue(a.alignment_time_conflict.all())
        self.assertTrue(a['움직임지수'].isna().all())

    def test_gateway_unit_conflict_stays_conservative(self):
        d = self.motion().rename(columns={'NO': 'c01', '환자번호': 'c02', '측정일시': 'c04',
              '움직임지수': 'c05', '자세': 'c07', '재실': 'c09', '이탈': 'c08', '부동시간': 'c06'})
        d['c03'] = 'D0'; d['c07'] = ['ml', '%']
        a = self.aligned(d, 'gateway')
        self.assertTrue(a[['c05', 'c06', 'c08']].isna().all().all())

    def test_consensus_cannot_bridge_filters(self):
        d = self.motion().iloc[[0]].copy()
        d = pd.concat([d] * 12, ignore_index=True)
        d['측정일시'] = pd.date_range('2026-01-01', periods=12, freq='min', tz='Asia/Seoul')
        d['움직임지수'] = np.arange(12, dtype=float)
        other = d.iloc[[5]].copy(); other['자세'] = 'PRONE'
        d = pd.concat([d, other], ignore_index=True)
        a = self.aligned(d)
        p = {'train_end': '2026-01-02T00:00:00+09:00', 'validation_end': '2026-01-03T00:00:00+09:00', 'purge_minutes': 30}
        s, _ = process_signals(a, 'motion', {'grid_seconds': 60, 'reset_at_posture_change': True}, p)
        self.assertEqual(s['움직임지수'].iloc[5], 5)
        for c in ['움직임지수__ma3', '움직임지수__ema3', '움직임지수__ma3_observed_run']:
            self.assertTrue(s[c].iloc[5:8].isna().all())
        f = feature_frame(s)
        self.assertTrue(f.filter(regex='^posture_(SUPINE|PRONE)$').iloc[5].isna().all())
        self.assertEqual(f.duplicate_conflict.iloc[5], 1)

    def test_window_preserves_mask_not_disputed_value(self):
        m = pd.DataFrame({'stream_id': ['motion:P0'] * 30, 'patient': ['P0'] * 30, 'split': ['train'] * 30,
                         'conflict': [False] * 29 + [True], 'time': pd.date_range('2026-01-01', periods=30, freq='min'),
                         '움직임지수': list(np.arange(29, dtype=float)) + [np.nan]})
        f = pd.DataFrame({'motion_raw': m['움직임지수'], 'duplicate_conflict': m.conflict.astype(float)})
        scaler = fit_scaler(f, m.split.eq('train'))
        cfg = {'window_samples': 30, 'stride_samples': 30, 'grid_seconds': 60, 'minimum_real_samples': 15,
               'minimum_observed_fraction': .8, 'maximum_missing_run': 2, 'reject_conflicted_windows': False}
        with tempfile.TemporaryDirectory() as tmp:
            meta, rejected, shapes = make_windows(m, f, scaler, cfg, tmp)
            self.assertEqual(shapes['train'][0], 1)
            b = load_inputs(Path(tmp) / 'train.npz')
            self.assertFalse(b['feature_mask'][0, -1, 0])
            self.assertTrue(b['time_mask'][0, -1])
            self.assertEqual(meta.conflict_samples.iloc[0], 1)
            # Same missingness thresholds still reject three consecutive gaps.
            m.loc[27:, '움직임지수'] = np.nan
            f.motion_raw = m['움직임지수']
            _, rejected, _ = make_windows(m, f, scaler, cfg, tmp)
            self.assertIn('long_missing_run', rejected.reasons.iloc[0])

    def test_patient_overlap_guard(self):
        m = pd.DataFrame({'split': ['train', 'validation', 'test'], 'patient': ['A', 'B', 'B']})
        with self.assertRaises(ValueError): require_patient_disjoint(m)
        m.patient = ['A', 'B', 'C']; require_patient_disjoint(m)

    def test_profile_keeps_matching_masks_and_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            X=np.array([[[1.,0.,3.],[0.,0.,0.]]],dtype=np.float32)
            M=np.array([[[True,False,True],[False,False,False]]]);T=np.array([[True,False]])
            np.savez(p/'test.npz',X=X,feature_mask=M,time_mask=T,feature_names=np.array(['a','b','c']),
                     y=np.array([-1]),label_mask=np.array([False]))
            (p/'feature_profiles.json').write_text(json.dumps({'profiles':{'compact':['c','b']}}))
            b=load_inputs(p/'test.npz',profile='compact')
            self.assertEqual(b['feature_names'].tolist(),['c','b'])
            np.testing.assert_array_equal(b['X'],X[:,:,[2,1]])
            np.testing.assert_array_equal(b['feature_mask'],M[:,:,[2,1]])
            self.assertEqual(b['sequence_input'].shape,(1,2,4))
            self.assertTrue((b['sequence_input'][~T]==0).all())
            with self.assertRaises(ValueError):load_inputs(p/'test.npz',profile='undefined')


if __name__ == '__main__': unittest.main()
