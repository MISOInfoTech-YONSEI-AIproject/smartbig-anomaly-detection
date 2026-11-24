import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from model_core import feature_frame,gate,thresholds,Detector
from predict import predict

class Echo:
    def score(self,f):return np.array([f.motion_mean.iloc[0]])

class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.constants=dict(low=.1,high=.4,center=.2,scale=.1)
        self.bundle=dict(model=Echo(),thresholds={'alarm_05':.3},constants=self.constants)
    def test_mask_zero_and_no_gap_jump(self):
        x=np.array([[0.,999.,1.]+[1.]*27]);m=np.ones_like(x,bool);m[0,1]=False
        original=x.copy();f=feature_frame(x,m,np.array([[np.nan,np.nan,0.]]),**self.constants)
        np.testing.assert_array_equal(x,original)
        self.assertEqual(f.delta_abs_max.iloc[0],0.)
        self.assertAlmostEqual(f.motion_mean.iloc[0],28/29)
        self.assertAlmostEqual(f.zero_fraction.iloc[0],1/29)
    def test_quality_gate(self):
        m=np.ones(30,bool);m[:3]=False
        self.assertFalse(gate(np.ones(30),m))
        m=np.ones(30,bool);m[[0,3,6,9,12,15]]=False
        self.assertTrue(gate(np.ones(30),m))
        m[18]=False;self.assertFalse(gate(np.ones(30),m))
    def test_tied_alarm_cap(self):
        y=np.r_[np.zeros(100),np.ones(100)];s=np.r_[np.ones(100),np.ones(100)*2]
        ts=thresholds(y,s)
        self.assertLessEqual(np.mean(s[y==0]>=ts['alarm_05']),.05)
    def test_history_fallback(self):
        x=np.ones((1,30))*.2;m=np.ones_like(x,bool)
        a=feature_frame(x,m,np.array([[np.nan,np.nan,np.nan]]),**self.constants)
        b=feature_frame(x,m,np.array([[99.,99.,0.]]),**self.constants)
        self.assertEqual(a.relative_mean.iloc[0],b.relative_mean.iloc[0])
    def test_inference_not_clinical(self):
        r=predict(self.bundle,{'motion':[.2]*30,'mask':[True]*30})
        self.assertEqual(r['status'],'scored');self.assertFalse(r['review_required'])
        self.assertEqual(r['clinical_risk'],'not_evaluated');self.assertFalse(r['operating_policy_confirmed'])
    def test_inference_bad_mask_and_timing(self):
        with self.assertRaises(ValueError):predict(self.bundle,{'motion':[.2]*30,'mask':[1]*30})
        with self.assertRaises(ValueError):predict(self.bundle,{'motion':[.2]*30,'mask':[True]*30,'timestamps':['2026-11-24T10:00:00+09:00']*30})
    def test_insufficient_data_no_score(self):
        r=predict(self.bundle,{'motion':[.2]*30,'mask':[False]*10+[True]*20})
        self.assertEqual(r['status'],'insufficient_data');self.assertIsNone(r['anomaly_score'])
    def test_model_feature_whitelist(self):
        import pandas as pd
        train=pd.DataFrame({'motion_mean':np.arange(30)/30,'label':np.arange(30)%2})
        d=Detector(dict(scaler='standard',neighbors=5,metric='euclidean'),['motion_mean']).fit(train)
        a=d.score(train);train['label']=999
        np.testing.assert_array_equal(a,d.score(train))

if __name__=='__main__':unittest.main()
