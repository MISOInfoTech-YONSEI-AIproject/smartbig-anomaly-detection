import sys,unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from inference import MotionForecaster

class InferenceContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model=MotionForecaster()
    def setUp(self):
        self.x=np.zeros((30,13),dtype=np.float32)
        self.mask=np.ones_like(self.x,dtype=bool)
        self.times=pd.date_range('2026-01-01',periods=30,freq='min',tz='UTC')
    def call(self,**overrides):
        args=dict(values=self.x,feature_mask=self.mask,feature_names=self.model.features,
                  timestamps=self.times,standardized=True)
        args.update(overrides)
        return self.model.predict(**args)
    def test_forecast(self):self.assertEqual(self.call()['status'],'forecast_available')
    def test_no_clinical_label(self):self.assertIsNone(self.call()['clinical_risk_label'])
    def test_no_threshold(self):self.assertIsNone(self.call()['threshold'])
    def test_no_future_score(self):self.assertIsNone(self.call()['anomaly_candidate_score'])
    def test_missing_not_zero(self):self.assertIsNone(self.call(next_motion=0)['anomaly_candidate_score'])
    def test_all_missing(self):self.assertEqual(self.call(feature_mask=np.zeros_like(self.mask))['status'],'insufficient_data')
    def test_long_gap(self):
        self.mask[3:6,0]=False
        self.assertEqual(self.call()['status'],'insufficient_data')
    def test_low_coverage(self):
        self.mask[::4,0]=False
        self.assertEqual(self.call()['status'],'insufficient_data')
    def test_masked_placeholder(self):
        self.mask[5,0]=False;a=self.call()['forecast_motion'];self.x[5,0]=9999
        self.assertEqual(a,self.call()['forecast_motion'])
    def test_raw_scaling(self):
        raw=self.x*self.model.scales+self.model.centers
        self.assertAlmostEqual(self.call()['forecast_motion'],self.call(values=raw,standardized=False)['forecast_motion'],places=7)
    def test_order(self):
        with self.assertRaises(ValueError):self.call(feature_names=self.model.features[::-1])
    def test_shape(self):
        with self.assertRaises(ValueError):self.call(values=self.x[:29])
    def test_mask_format(self):
        bad=self.mask.astype(int);bad[0,0]=2
        with self.assertRaises(ValueError):self.call(feature_mask=bad)
    def test_observed_nan(self):
        self.x[0,0]=np.nan
        with self.assertRaises(ValueError):self.call()
    def test_timestamp(self):
        bad=list(self.times);bad[2]=bad[1]
        with self.assertRaises(ValueError):self.call(timestamps=bad)
    def test_next_timestamp(self):
        with self.assertRaises(ValueError):self.call(next_motion=.2,next_motion_observed=True,next_timestamp=self.times[-1])
    def test_next_missing(self):
        with self.assertRaises(ValueError):self.call(next_motion_observed=True,next_timestamp=self.times[-1]+pd.Timedelta(minutes=1))
    def test_error(self):
        result=self.call(next_motion=.2,next_motion_observed=True,next_timestamp=self.times[-1]+pd.Timedelta(minutes=1))
        self.assertAlmostEqual(result['anomaly_candidate_score'],abs(.2-result['forecast_motion']))

if __name__=='__main__':unittest.main()
