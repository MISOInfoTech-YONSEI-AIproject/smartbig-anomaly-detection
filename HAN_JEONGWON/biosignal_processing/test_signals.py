import unittest,json
from pathlib import Path
import numpy as np
import pandas as pd
from process_signals import process_channel,features

CFG=json.loads(Path(__file__).with_name('config.json').read_text(encoding='utf-8'))

def fixture(n=30):
 return pd.DataFrame({'patient_id':['example']*n,'event_time':pd.date_range('2026-06-01',periods=n,freq='min',tz='Asia/Seoul'),
  'device_id':['device_a']*n,'reported_unit':['mL']*n,'signal_quality':['GOOD']*n,
  'value_1':np.array([10+(i%5) for i in range(n)],dtype=float),'value_2':np.arange(n,dtype=float),
  'gateway_conflict':[False]*n,'motion_conflict':[False]*n,'before_admission':[False]*n})

class SignalTests(unittest.TestCase):
 def test_online_starts_but_remains_provisional(self):
  x=process_channel(fixture(),'value_1',CFG)
  self.assertEqual(x.online_trend.notna().sum(),len(x))
  self.assertTrue(x.loc[:1,'online_provisional'].all())
  self.assertTrue(x.loc[:1,'smoothed'].isna().all())
  self.assertFalse(x.is_imputed.any())
 def test_online_does_not_fill_missing_or_bad_quality(self):
  a=fixture();a.loc[10,'value_1']=np.nan;a.loc[15,'signal_quality']='INVALID'
  x=process_channel(a,'value_1',CFG)
  self.assertTrue(x.loc[[10,15],'online_trend'].isna().all())
  self.assertTrue(x.loc[11,'online_provisional'])
 def test_split_resets_all_filter_state(self):
  a=fixture();a['split_group']='train';a.loc[15:,'split_group']='validation'
  x=process_channel(a,'value_1',CFG)
  self.assertEqual(x.loc[15,'online_trend'],a.loc[15,'value_1'])
  self.assertTrue(pd.isna(x.loc[15,'historical_baseline']))
  self.assertTrue(pd.isna(x.loc[15,'delta_raw_per_minute']))
 def test_new_features_are_causal(self):
  a=fixture();b=a.copy();b.loc[20:,'value_1']=-1000
  x=process_channel(a,'value_1',CFG);y=process_channel(b,'value_1',CFG)
  for c in ['online_trend','historical_baseline','baseline_deviation','residual_raw_minus_online']:
   np.testing.assert_allclose(x.loc[:19,c],y.loc[:19,c],equal_nan=True)
 def test_observed_ratio_denominator(self):
  a=fixture();a.loc[:14,'value_1']=0.;a.loc[15:,'value_1']=np.nan
  f=features(process_channel(a,'value_1',CFG),CFG)
  self.assertEqual(f.iloc[0].raw_zero_ratio,1.)
  self.assertTrue(pd.isna(f.iloc[1].raw_zero_ratio))
 def test_causal_future_perturbation(self):
  a=fixture();b=a.copy();b.loc[20:,'value_1']=999999
  x=process_channel(a,'value_1',CFG);y=process_channel(b,'value_1',CFG)
  for c in ['median_trailing','smoothed','delta_raw_per_minute','past_median','past_iqr']:
   np.testing.assert_allclose(x.loc[:19,c],y.loc[:19,c],equal_nan=True)
 def test_reference_median_ewma(self):
  a=fixture();x=process_channel(a,'value_1',CFG)
  expected=[np.nan,np.nan];state=None
  for i in range(2,len(a)):
   med=float(np.median(a.value_1.iloc[i-2:i+1]))
   state=med if state is None else .3*med+.7*state
   expected.append(state)
  np.testing.assert_allclose(x.smoothed,expected,equal_nan=True)
 def test_missing_resets_and_is_not_filled(self):
  a=fixture();a.loc[10,'value_1']=np.nan;x=process_channel(a,'value_1',CFG)
  self.assertTrue(x.loc[10:12,'smoothed'].isna().all());self.assertTrue(pd.isna(x.loc[11,'delta_raw_per_minute']))
 def test_quality_and_conflict(self):
  a=fixture();a.loc[7,'signal_quality']='INVALID';a.loc[12,'gateway_conflict']=True
  x=process_channel(a,'value_1',CFG);self.assertTrue(x.loc[[7,12],'smoothed'].isna().all())
  np.testing.assert_allclose(x.raw_value,a.value_1)
 def test_unit_boundary(self):
  a=fixture();a.loc[10:,'reported_unit']='rpm';x=process_channel(a,'value_2',CFG)
  self.assertTrue(pd.isna(x.loc[10,'delta_raw_per_minute']));self.assertTrue(x.loc[10:11,'smoothed'].isna().all())
 def test_unknown_unit_blocks_second_channel(self):
  a=fixture();a.loc[10,'reported_unit']=None;x=process_channel(a,'value_2',CFG)
  self.assertFalse(x.loc[10,'valid_input'])
 def test_clock_gap_resets(self):
  a=fixture();a.loc[10:,'event_time']+=pd.Timedelta(minutes=2)
  x=process_channel(a,'value_1',CFG);self.assertTrue(pd.isna(x.loc[10,'smoothed']))
 def test_device_change_resets(self):
  a=fixture();a.loc[10:,'device_id']='device_b';x=process_channel(a,'value_1',CFG)
  self.assertTrue(pd.isna(x.loc[10,'delta_raw_per_minute']))
 def test_all_missing(self):
  a=fixture();a.value_1=np.nan;x=process_channel(a,'value_1',CFG)
  self.assertEqual(len(x),len(a));self.assertTrue(x.smoothed.isna().all())
 def test_flatline_is_candidate_not_deleted(self):
  a=fixture();a.value_1=7.;x=process_channel(a,'value_1',CFG)
  self.assertTrue(x.loc[4:,'flatline_candidate'].all());self.assertEqual(x.raw_value.count(),len(a))
 def test_window_no_future_and_no_clinical_claim(self):
  x=process_channel(fixture(),'value_1',CFG);f=features(x,CFG)
  self.assertTrue((f.last_event_time<f.window_end).all());self.assertFalse(f.clinical_model_eligible.any())

class ContractTests(unittest.TestCase):
 def test_training_allowlist_and_train_only_fit(self):
  from model_inputs import prepare,FEATURES
  a=pd.DataFrame({c:np.arange(30,dtype=float) for c in FEATURES})
  a['patient_id']='synthetic';a['device_id']='d';a['channel']='value_1';a['unit_group']='unit_unconfirmed'
  a['window_start']=pd.date_range('2026-01-01',periods=30,freq='15min',tz='UTC');a['window_end']=a.window_start+pd.Timedelta('15min')
  a['split_group']=['train']*10+['validation']*10+['test']*10;a['quality_eligible']=True
  a['legacy_total_score']=999;a['label']=1
  x,p=prepare(a);b=a.copy();b.loc[10:,FEATURES]=999999;y,q=prepare(b)
  self.assertEqual(p,q)
  for df in x.values():self.assertFalse(any('legacy' in c or c=='label' for c in df))
  np.testing.assert_allclose(next(iter(x.values())).loc[:9,'raw_mean'],next(iter(y.values())).loc[:9,'raw_mean'])
 def test_label_review_never_approves_training(self):
  from label_audit import audit
  t=pd.Timestamp('2026-01-01',tz='UTC')
  labels=pd.DataFrame({'patient_id':['example']*4,'label_start':[t,t,t,t+pd.Timedelta(days=2)],
   'label_end':[t,t,t,t+pd.Timedelta(days=2)],'label_source':['관리자판정','시나리오','관리자판정','관리자판정'],
   'review_status':['확정','확정','대기','확정'],'label':[1,1,1,1]})
  ranges=pd.DataFrame({'patient_id':['example'],'observation_start':[t],'observation_end':[t+pd.Timedelta(hours=3)]})
  r=audit(labels,ranges)
  self.assertEqual(r.candidate_for_review.tolist(),[True,False,False,False])
  self.assertFalse(r.approved_for_training.any())

if __name__=='__main__':unittest.main()
