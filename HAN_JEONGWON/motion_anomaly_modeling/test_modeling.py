import unittest
import numpy as np
import torch
from modeling import canonical,quality,features,Statistical,Neural,threshold_balanced,metrics

class Contracts(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(17);self.x=self.rng.normal(size=(40,30)).astype('float32');self.m=np.ones_like(self.x,bool);self.m[:,8]=False
        torch.set_num_threads(2)
    def test_invalid_values_are_not_observations(self):
        a=self.x.copy();a[~self.m]=np.nan
        b=self.x.copy();b[~self.m]=1e20
        np.testing.assert_array_equal(canonical(a,self.m)[0],canonical(b,self.m)[0])
        np.testing.assert_allclose(features(a,self.m,0),features(b,self.m,0))
    def test_quality_rejects_long_gap_or_sparse_window(self):
        m=self.m.copy();m[0,12:15]=False;m[1,:8]=False
        self.assertFalse(quality(m)[0]);self.assertFalse(quality(m)[1]);self.assertTrue(quality(m)[2])
    def test_heldout_block_is_not_visible_to_model(self):
        for kind in ['CNN1D','PatchTST']:
            model=Neural(kind).eval();a=torch.from_numpy(self.x[:3]);m=torch.from_numpy(self.m[:3]);b=a.clone();b[:,10:15]+=999
            with torch.no_grad():p,t=model.recover(a,m,2);q,u=model.recover(b,m,2)
            torch.testing.assert_close(p[t],q[u]);self.assertTrue(torch.equal(t,u))
    def test_shared_mask_features_and_statistical_scores(self):
        for kind,param in [('Rule',0),('LOF',20),('IsolationForest',32),('PCA',.8)]:
            model=Statistical(kind,param,17,0).fit(self.x,self.m)
            a=self.x[:4].copy();a[~self.m[:4]]=np.nan
            np.testing.assert_allclose(model.score(a,self.m[:4]),model.score(self.x[:4],self.m[:4]))
    def test_threshold_is_finite_and_score_direction_is_high_anomaly(self):
        y=np.array([0,0,0,1,1,1]);s=np.array([0.,1,2,3,4,5]);t=threshold_balanced(y,s)
        r=metrics(y,s,t);self.assertEqual(r['f1'],1);self.assertEqual(r['ap'],1);self.assertEqual(r['reference_alert_rate'],0)
    def test_neural_scores_deterministic_and_invalid_nan_safe(self):
        for kind in ['CNN1D','PatchTST']:
            model=Neural(kind);a=self.x[:2].copy();a[~self.m[:2]]=np.nan
            np.testing.assert_allclose(model.score(a,self.m[:2]),model.score(self.x[:2],self.m[:2]),atol=1e-6)

if __name__=='__main__':unittest.main()
