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

if __name__=='__main__':unittest.main()
