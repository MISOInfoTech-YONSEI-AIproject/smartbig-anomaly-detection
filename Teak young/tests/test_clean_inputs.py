"""동일값·충돌 분리와 결측·과거 이력·학습 전용 표시 기준을 검사한다."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from clean_inputs import resolve_records,fit_motion_flag,make_motion_inputs,MODEL_COLUMNS

def records(values):
    n=len(values)
    return pd.DataFrame({'row_key':[f'fake-{i}' for i in range(n)],'source_row':np.arange(n)+1,
        'patient_id_candidate':['P_FAKE']*n,'patient_id_candidate_format_mismatch':False,
        'timestamp_kst':pd.date_range('2026-01-01',periods=n,freq='min',tz='Asia/Seoul'),
        'motion_index':values,'split':['train']*n,'raw_value':[str(x) for x in values]})

class CleanInputsTests(unittest.TestCase):
    def test_same_value_duplicate_keeps_one_with_audit(self):
        d=records([0.,0.,.5]);d.loc[1,'timestamp_kst']=d.loc[0,'timestamp_kst']
        clean,audit,count=resolve_records(d,'motion')
        self.assertEqual(len(clean),2);self.assertEqual(count['duplicate_extra_rows'],1)
        self.assertEqual(audit.action.tolist(),['kept','duplicate_extra','kept'])
        self.assertEqual(clean.motion_index.iloc[0],0.)

    def test_conflicting_values_quarantine_whole_group(self):
        d=records([0.,.3,.5]);d.loc[1,'timestamp_kst']=d.loc[0,'timestamp_kst']
        clean,audit,count=resolve_records(d,'motion')
        self.assertEqual(len(clean),1);self.assertEqual(count['conflict_rows'],2)
        self.assertTrue(audit.loc[audit.action.eq('conflicting_values'),'canonical_row_key'].isna().all())

    def test_same_missing_state_duplicate_keeps_one_without_filling(self):
        d=records([np.nan,np.nan]);d.loc[1,'timestamp_kst']=d.loc[0,'timestamp_kst']
        clean,_,_=resolve_records(d,'motion')
        self.assertEqual(len(clean),1);self.assertTrue(clean.motion_index.isna().all())

    def test_gateway_device_and_unit_tokens_not_merged(self):
        d=records([0.,0.]);d.loc[1,'timestamp_kst']=d.loc[0,'timestamp_kst']
        for c in ['c05_numeric','c06_numeric','c08_numeric']:d[c]=1.
        d['device_id_candidate']=['A_FAKE','B_FAKE'];d['c07_unit_token_unmapped']='ml'
        self.assertEqual(len(resolve_records(d,'gateway')[0]),2)
        d['device_id_candidate']='A_FAKE';d.loc[1,'c07_unit_token_unmapped']='%'
        self.assertEqual(resolve_records(d,'gateway')[2]['conflict_rows'],2)

    def test_unselected_state_difference_does_not_drop_same_motion(self):
        d=records([.2,.2]);d.loc[1,'timestamp_kst']=d.loc[0,'timestamp_kst'];d['posture']=['1','unknown']
        clean,_,_=resolve_records(d,'motion');self.assertEqual(len(clean),1)

    def test_missing_value_history_uses_only_past_and_keeps_nan(self):
        d=records([np.nan,0.,np.nan,.9]);rule=fit_motion_flag(d)
        x=make_motion_inputs(d,rule)
        self.assertTrue(np.isnan(x.motion_index.iloc[0]));self.assertTrue(np.isnan(x.motion_index.iloc[2]))
        self.assertFalse(x.observation_history_available.iloc[0])
        self.assertTrue(np.isnan(x.seconds_since_last_observation.iloc[0]))
        self.assertEqual(x.seconds_since_last_observation.iloc[2],60)
        self.assertEqual(x.motion_index.iloc[1],0.)

    def test_future_values_do_not_change_previous_inputs(self):
        d=records([.2,np.nan,.3]);rule=fit_motion_flag(d)
        a=make_motion_inputs(d,rule);d.loc[2,'motion_index']=.99;b=make_motion_inputs(d,rule)
        pd.testing.assert_frame_equal(a[MODEL_COLUMNS].iloc[:2],b[MODEL_COLUMNS].iloc[:2])

    def test_partition_history_resets_and_gaps_break_sequences(self):
        d=records([.2,np.nan,np.nan,.5]);d.loc[1:,'split']='test'
        d.loc[3,'timestamp_kst']+=pd.Timedelta(minutes=1)
        x=make_motion_inputs(d,fit_motion_flag(d.iloc[:1]))
        self.assertFalse(x.observation_history_available.iloc[1]);self.assertTrue(np.isnan(x.seconds_since_last_observation.iloc[1]))
        self.assertNotEqual(x.sequence_id.iloc[2],x.sequence_id.iloc[3])

    def test_outlier_rule_is_train_only_and_does_not_clip(self):
        train=records(np.linspace(0,.2,40));rule=fit_motion_flag(train)
        future=records([100.]);future['split']='test'
        x=make_motion_inputs(future,rule)
        self.assertTrue(x.motion_statistical_extreme.iloc[0]);self.assertEqual(x.motion_index.iloc[0],100.)
        self.assertLess(rule['upper'],1)

    def test_nonfinite_is_unusable_not_zero(self):
        d=records([0.,np.inf,np.nan]);x=make_motion_inputs(d,fit_motion_flag(d))
        self.assertTrue(x.motion_nonfinite.iloc[1]);self.assertTrue(np.isnan(x.motion_index.iloc[1]))
        self.assertEqual(x.motion_index.iloc[0],0.)

    def test_invalid_key_audited(self):
        d=records([.2,.3]);d.loc[0,'timestamp_kst']=pd.NaT
        clean,audit,count=resolve_records(d,'motion')
        self.assertEqual(count['invalid_key_rows'],1);self.assertEqual(len(clean),1)

    def test_ambiguous_date_cannot_discard_clear_observation(self):
        d=records([.2,.9]);d.loc[1,'timestamp_kst']=d.loc[0,'timestamp_kst']
        d['time_date_order_status']=['syntax_unambiguous_or_unparsed','ambiguous_candidate_MDY']
        clean,audit,count=resolve_records(d,'motion')
        self.assertEqual(len(clean),1);self.assertEqual(clean.motion_index.iloc[0],.2)
        self.assertEqual(count['conflict_rows'],0);self.assertEqual(count['ambiguous_date_rows'],1)
        self.assertEqual(audit.action.iloc[1],'unresolved_date')

if __name__=='__main__':unittest.main()
