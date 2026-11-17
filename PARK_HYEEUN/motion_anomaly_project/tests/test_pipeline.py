import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from motion_experiment import extract, prepare, run


def synthetic():
    rng = np.random.default_rng(2026)
    records = []
    for patient in range(44):
        split = 'train' if patient < 28 else ('validation' if patient < 36 else 'test')
        x = np.clip(rng.normal(.2, .1, 60), 0, 1)
        if patient in [32, 40]: x[12:20] = .95
        for j in range(60):
            mask = int(j not in [4, 33])
            records.append(dict(patient_id=f'P{patient:04d}', device_id=f'D{patient:04d}',
                split_group_id=f'G{patient:04d}', sequence_id=f'S{patient:04d}', split=split,
                timestamp=(pd.Timestamp('2026-06-01', tz='Asia/Seoul')+pd.Timedelta(minutes=j)).isoformat(),
                motion_index=x[j] if mask else np.nan, motion_index_mask=mask,
                motion_residual_ma3=x[j]-.2 if mask else np.nan, motion_residual_ma3_mask=mask,
                immobility_raw=float(j), immobility_raw_mask=1,
                motion_conflict=0, motion_conflict_motion_index=0))
    return pd.DataFrame(records)


class PipelineTests(unittest.TestCase):
    def test_masked_zero_and_gap(self):
        p = pd.DataFrame({'motion_index':[0.,99.,1.,3.], 'motion_index_mask':[1,0,1,1]})
        original = p.copy(deep=True)
        f = extract(p,.1,.9)
        pd.testing.assert_frame_equal(p, original)
        self.assertAlmostEqual(f['motion_mean'],4/3)
        self.assertEqual(f['delta_mean'],2.)
        self.assertTrue(np.isnan(f['accel_mean']))
        self.assertEqual(f['zero_fraction'],1/3)

    def test_feature_count(self):
        self.assertEqual(len(extract(synthetic().iloc[:30],.1,.4)),104)

    def test_boundaries_and_no_train_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'data.csv'
            data = synthetic(); data.to_csv(path,index=False)
            _, windows, _, thresholds = prepare(path)
            self.assertEqual(len(windows),88)
            data.loc[data.split.eq('test'),'motion_index'] = .99
            data.to_csv(path,index=False)
            self.assertEqual(prepare(path)[3],thresholds)
            data.loc[0,'device_id'] = 'D0040'
            data.to_csv(path,index=False)
            with self.assertRaisesRegex(ValueError,'overlaps'): prepare(path)
            data = synthetic()
            data.loc[15,'timestamp'] = (pd.Timestamp(data.loc[15,'timestamp'])+pd.Timedelta(seconds=1)).isoformat()
            data.to_csv(path,index=False)
            windows = prepare(path)[1]
            self.assertLess(len(windows),88)
            for w in windows:
                self.assertTrue(w.timestamp.diff().iloc[1:].dt.total_seconds().eq(60).all())

    def test_five_models_and_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, out = Path(tmp)/'data.csv', Path(tmp)/'results'
            synthetic().to_csv(path,index=False)
            run(path,out,include_test=True)
            metrics = pd.read_csv(out/'comparison.csv')
            self.assertEqual(len(metrics),10)
            self.assertEqual(metrics.model.nunique(),5)
            self.assertTrue(metrics.seed_top_jaccard.between(0,1).all())
            for split in ['validation','test']:
                scores = pd.read_csv(out/f'{split}_scores.csv')
                self.assertEqual(len(scores),16)
                self.assertTrue(np.isfinite(scores.filter(like='_score').to_numpy()).all())
                self.assertEqual(len(list(out.glob(f'{split}_*_waveforms.png'))),5)

if __name__ == '__main__': unittest.main()
