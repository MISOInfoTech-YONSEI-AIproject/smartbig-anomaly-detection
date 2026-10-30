import sys,unittest,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from filters import filter_signal,observation_age,CAUSAL,trailing_hampel_flag
from pipeline import align_table,fit_scaler,transform,assign_split,make_windows,process_signals
from load_inputs import load_inputs,input_smoke_check

class SignalTests(unittest.TestCase):
    def test_ma_formula_and_warmup(self):
        y=filter_signal([1,2,3,4])['ma3'];self.assertTrue(np.isnan(y[:2]).all());np.testing.assert_allclose(y[2:],[2,3])
    def test_causal_prefix_invariance(self):
        x=np.sin(np.arange(60)/3);z=x.copy();z[30:]=1e6
        a,b=filter_signal(x),filter_signal(z)
        for c in CAUSAL:np.testing.assert_allclose(a[c][:30],b[c][:30],equal_nan=True)
    def test_missing_breaks_filter(self):
        y=filter_signal([1,2,3,np.nan,10,11,12])['ma3'];self.assertTrue(np.isnan(y[3:6]).all());self.assertEqual(y[6],11)
    def test_context_boundary_resets(self):
        y=filter_signal([1,1,1,100,100,100],[True,False,False,True,False,False])['ma3'];self.assertTrue(np.isnan(y[3:5]).all());self.assertEqual(y[5],100)
    def test_offline_not_on_short_runs(self):
        a=filter_signal([1,2,3]);self.assertTrue(np.isnan(a['sg5_offline']).all());self.assertTrue(np.isnan(a['butter6_offline']).all())
    def test_age_never_uses_future(self):np.testing.assert_equal(observation_age([np.nan,0,np.nan,np.nan,3]),[-1,0,60,120,0])
    def test_scaler_ignores_test_outlier(self):
        f=pd.DataFrame({'x':[1,2,3,1e9]});s=fit_scaler(f,pd.Series([True,True,True,False]));self.assertEqual(s['center']['x'],2)
    def test_zero_and_missing_distinct(self):
        f=pd.DataFrame({'x':[0,np.nan,2]});s=fit_scaler(f,pd.Series([True,True,True]));z,m=transform(f,s);self.assertTrue(m[0,0]);self.assertFalse(m[1,0]);self.assertEqual(z[1,0],0)
    def test_test_only_feature_disabled(self):
        f=pd.DataFrame({'x':[np.nan,np.nan,2]});s=fit_scaler(f,pd.Series([True,True,False]));z,m=transform(f,s);self.assertFalse(m.any());self.assertTrue((z==0).all())
    def test_duplicate_conflict_and_identical(self):
        d=pd.DataFrame({'_row_id':['motion:1','motion:2','motion:3','motion:4'],'_source_row':[1,2,3,4],
          'NO':['1','2','3','4'],'환자번호':['P00000']*4,'측정일시':pd.to_datetime(['2026-01-01 00:00','2026-01-01 00:00','2026-01-01 00:01','2026-01-01 00:01']).tz_localize('Asia/Seoul'),
          '움직임지수':[0.,0.,1.,2.],'부동시간':[0.]*4,'재실':['1']*4,'이탈':['0']*4,'자세':['SUPINE']*4})
        a,p,s,o=align_table(d,'motion',{'grid_seconds':60});self.assertEqual(len(a),2);self.assertEqual(a['움직임지수'].iloc[0],0);self.assertTrue(np.isnan(a['움직임지수'].iloc[1]));self.assertEqual(o['identical_excess_rows'],1);self.assertEqual(len(p),4)
    def test_ceil_alignment_never_moves_future_into_past(self):
        d=pd.DataFrame({'_row_id':['motion:1','motion:2'],'_source_row':[1,2],'NO':['1','2'],'환자번호':['P00000']*2,
          '측정일시':pd.to_datetime(['2026-01-01 00:00:05','2026-01-01 00:02:05']).tz_localize('Asia/Seoul'),
          '움직임지수':[1.,2.],'부동시간':[0.,0.],'재실':['1']*2,'이탈':['0']*2,'자세':['SUPINE']*2})
        a,p,s,o=align_table(d,'motion',{'grid_seconds':60});self.assertEqual(a.time.iloc[0].minute,1);self.assertEqual(o['inserted_rows'],1);self.assertTrue((p['_bin']>=p['측정일시']).all())
    def test_split_purge(self):
        t=pd.Series(pd.date_range('2026-01-01',periods=180,freq='min',tz='Asia/Seoul'))
        p={'train_end':t[60].isoformat(),'validation_end':t[120].isoformat(),'purge_minutes':30};s=assign_split(t,p)
        self.assertEqual(s[59],'train');self.assertEqual(s[60],'purged');self.assertEqual(s[90],'validation');self.assertEqual(s[150],'test')
    def test_raw_recoverable_from_ma_and_residual(self):
        x=np.arange(10,dtype=float)**2;a=filter_signal(x)['ma3'];k=np.isfinite(a);np.testing.assert_allclose(a[k]+(x-a)[k],x[k])
    def test_hampel_unassessed_is_missing(self):
        y=trailing_hampel_flag([1]*10);self.assertTrue(np.isnan(y).all())
        y=trailing_hampel_flag([1,2,3,4,5,6,7,100]);self.assertEqual(y[-1],1)
    def test_padding_and_label_guard(self):
        m=pd.DataFrame({'stream_id':['motion:P00000']*20,'patient':['P00000']*20,'split':['train']*20,'conflict':[False]*20,
            'time':pd.date_range('2026-01-01',periods=20,freq='min',tz='Asia/Seoul'),'움직임지수':np.arange(20,dtype=float)})
        f=pd.DataFrame({'motion_raw':m['움직임지수']});s=fit_scaler(f,m.split.eq('train'))
        cfg={'window_samples':30,'stride_samples':30,'grid_seconds':60,'minimum_real_samples':15,'minimum_observed_fraction':.8,'maximum_missing_run':2}
        with tempfile.TemporaryDirectory() as tmp:
            meta,rejected,shapes=make_windows(m,f,s,cfg,tmp);self.assertEqual(shapes['train'],[1,30,1]);self.assertEqual(meta.right_padding.iloc[0],10)
            a=load_inputs(Path(tmp)/'train.npz');self.assertTrue((a['X'][:,20:]==0).all());self.assertFalse(a['time_mask'][:,20:].any())
            with self.assertRaises(ValueError):load_inputs(Path(tmp)/'train.npz',require_labels=True)
            self.assertTrue(input_smoke_check(Path(tmp)/'train.npz')['finite'])
    def test_conflicted_window_rejected(self):
        m=pd.DataFrame({'stream_id':['motion:P00000']*30,'patient':['P00000']*30,'split':['train']*30,'conflict':[False]*29+[True],
            'time':pd.date_range('2026-01-01',periods=30,freq='min',tz='Asia/Seoul'),'움직임지수':np.arange(30,dtype=float)})
        f=pd.DataFrame({'motion_raw':m['움직임지수']});s=fit_scaler(f,m.split.eq('train'))
        cfg={'window_samples':30,'stride_samples':30,'grid_seconds':60,'minimum_real_samples':15,'minimum_observed_fraction':.8,'maximum_missing_run':2}
        with tempfile.TemporaryDirectory() as tmp:
            meta,rejected,shapes=make_windows(m,f,s,cfg,tmp);self.assertEqual(shapes['train'][0],0);self.assertIn('duplicate_conflict',rejected.reasons.iloc[0])
    def test_processed_features_no_future_dependence(self):
        t=pd.date_range('2026-01-01',periods=40,freq='min',tz='Asia/Seoul')
        d=pd.DataFrame({'stream_id':['motion:P00000']*40,'patient':['P00000']*40,'time':t,'conflict':[False]*40,
          '움직임지수':np.sin(np.arange(40)/3),'부동시간':np.arange(40,dtype=float),'재실':['1']*40,'이탈':['0']*40,'자세':['SUPINE']*40})
        plan={'train_end':'2026-01-02T00:00:00+09:00','validation_end':'2026-01-03T00:00:00+09:00','purge_minutes':30};cfg={'grid_seconds':60,'reset_at_posture_change':True}
        a,_=process_signals(d,'motion',cfg,plan);d.loc[20:,'움직임지수']=1e6;b,_=process_signals(d,'motion',cfg,plan)
        for c in ['움직임지수__ma3','움직임지수__ema3','움직임지수__ma3_observed_run','motion_residual_observed_run']:
            np.testing.assert_allclose(a[c].iloc[:20],b[c].iloc[:20],equal_nan=True)

if __name__=='__main__':unittest.main()
