import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from date_policy import parse_measurement_date
from evidence import startup_status, sharp_metrics, length_decision, label_readiness


class EvidenceTests(unittest.TestCase):
    def test_synthetic_date_order_resolves_only_matching_month(self):
        # Synthetic fixture, not a claim that this text appears in the supplied data.
        for value in ['06/07/2026', '07/06/2026', '06/07/26']:
            result, reason, _ = parse_measurement_date(value)
            self.assertEqual(result.strftime('%Y-%m-%d'), '2026-06-07')
            self.assertEqual(reason, 'resolved_by_sample_period')
    def test_explicit_other_month_is_not_coerced(self):
        for value in ['2026-07-06', '2025-06-07', '08/09/2026']:
            result, reason, _ = parse_measurement_date(value)
            self.assertTrue(pd.isna(result)); self.assertEqual(reason, 'outside_sample_period')
    def test_unambiguous_june_and_invalid_date(self):
        for value in ['2026-06-13 12:30:00', '202606131230', '06/13/2026 12:30', '13/06/2026 12:30']:
            result, reason, _ = parse_measurement_date(value)
            self.assertEqual(result.strftime('%Y-%m-%d %H:%M'), '2026-06-13 12:30')
        self.assertTrue(pd.isna(parse_measurement_date('2026-06-31')[0]))
    def test_warmup_missing_boundary_and_future_invariance(self):
        x = [1, 2, 3, np.nan, 4, 5, 6, 7]
        boundary = [True, False, False, False, False, False, True, False]
        count, status = startup_status(x, boundary)
        np.testing.assert_equal(count, [1, 2, 3, 0, 1, 2, 1, 2])
        self.assertEqual(status[2], 'ready_3_or_more'); self.assertEqual(status[3], 'ineligible_or_missing')
        a, _ = startup_status(x[:6], boundary[:6]); np.testing.assert_equal(a, count[:6])
    def test_sharp_pairs_do_not_join_patients(self):
        d = pd.DataFrame({'stream_id': ['a']*3+['b']*3, 'split': ['train']*6,
            'time': list(pd.date_range('2026-06-01', periods=6, freq='min')),
            'conflict': [False]*6, 'x': [0., 1., 5., 100., 101., 105.]})
        d['x__half'] = d.x/2
        row = sharp_metrics(d, 'x', ['half']).iloc[0]
        self.assertEqual(row.common_adjacent_pairs, 4)
        self.assertEqual(row.sharp_pairs, 2)
        self.assertEqual(row.sharp_change_ratio_median, .5)
    def test_sharp_empty_support_is_not_zero_distortion(self):
        d = pd.DataFrame({'stream_id': ['a']*3, 'split': ['train']*3,
            'time': pd.date_range('2026-06-01', periods=3, freq='min'),
            'conflict': [False]*3, 'x': [0., 1., 5.], 'x__none': [np.nan]*3})
        row = sharp_metrics(d, 'x', ['none']).iloc[0]
        self.assertEqual(row.common_points, 0); self.assertTrue(pd.isna(row.sharp_change_ratio_median))
    def test_length_choice_cannot_read_holdout_results(self):
        c = pd.DataFrame({'split': ['train', 'train', 'test', 'test'],
            'length_samples': [15, 30, 15, 30], 'retained_observations': [10, 20, 1e6, 0]})
        self.assertEqual(length_decision(c, {'window_samples': 30})['recommended_samples'], 30)
        c.loc[c.split.eq('test'), 'retained_observations'] = [0, 1e6]
        self.assertEqual(length_decision(c, {'window_samples': 30})['recommended_samples'], 30)
    def test_labels_need_actual_observed_time_and_never_auto_approve(self):
        times = pd.to_datetime(['2026-06-01 00:00', '2026-06-01 00:02']).tz_localize('Asia/Seoul')
        m = pd.DataFrame({'patient': ['a', 'a'], 'time': times, 'split': ['train']*2, '움직임지수': [1., 2.]})
        h = pd.DataFrame({'환자번호': ['a']*2, '시작': [times[0], times[0]+pd.Timedelta(minutes=1)],
            '종료': [times[0], times[0]+pd.Timedelta(minutes=1)], '검토상태': ['확정']*2,
            '판정출처': ['관리자판정']*2, '판정': ['1']*2})
        detail, _ = label_readiness(h, m)
        self.assertEqual(detail.review_candidate.tolist(), [True, False])
        self.assertFalse(detail.approved_for_training.any())

if __name__ == '__main__': unittest.main()
