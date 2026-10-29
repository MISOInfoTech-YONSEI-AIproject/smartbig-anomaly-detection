"""시간대의 9시간 중복 이동과 분할 간 시간 누출을 가상 데이터로 검사한다."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd

spec=importlib.util.spec_from_file_location('time_split',Path(__file__).resolve().parents[1]/'prepare_learning.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def observations(n=120):
    return pd.DataFrame({'patient_id_candidate':['P_FAKE']*n,
        'time_local_candidate':pd.date_range('2026-01-01',periods=n,freq='min'),
        'time_zone_evidence':['not_stated']*n,'patient_id_candidate_format_mismatch':[False]*n,
        'time_date_order_status':['syntax_unambiguous_or_unparsed']*n,
        'time_two_digit_year_assumption':[False]*n,'row_key':[f'fake-{i}' for i in range(n)],
        'source_row':np.arange(n)+1,'source_file':['fake.csv']*n,
        'motion_index':np.arange(n,dtype=float)/n,'c05_numeric':np.arange(n,dtype=float),
        'c06_numeric':np.arange(n,dtype=float),'c08_numeric':np.arange(n,dtype=float),
        'raw_c01':[str(i) for i in range(n)]})

class TimeSplitTests(unittest.TestCase):
    def test_localize_preserves_wall_clock_and_converts_utc(self):
        d=observations(1);k=m.add_korean_time(d)
        self.assertEqual(k.timestamp_kst.iloc[0].isoformat(),'2026-01-01T00:00:00+09:00')
        self.assertEqual(k.timestamp_utc.iloc[0].isoformat(),'2025-12-31T15:00:00+00:00')
        self.assertTrue(d.time_local_candidate.equals(k.time_local_candidate))
        self.assertEqual(k.timezone_policy.iloc[0],'KST_assumed_by_user_request')

    def test_already_aware_time_not_localized_twice(self):
        s=pd.Series(pd.to_datetime(['2026-01-01T00:00:00Z']))
        self.assertEqual(m.as_kst(s).iloc[0].hour,9)
        self.assertEqual(m.as_kst(m.as_kst(s)).iloc[0].hour,9)

    def test_source_kst_and_assumption_are_distinct(self):
        d=observations(2);d.loc[0,'time_zone_evidence']='KST_explicit_in_source'
        k=m.add_korean_time(d)
        self.assertEqual(k.timezone_policy.iloc[0],'KST_explicit_in_source')
        self.assertFalse(k.timezone_officially_confirmed.any())

    def test_same_time_across_patients_and_sensors_same_partition(self):
        a=m.add_korean_time(observations());b=a.copy();b['patient_id_candidate']='OTHER_FAKE'
        v,t,n=m.choose_boundaries(pd.concat([a.timestamp_kst,b.timestamp_kst]))
        frames={'motion':m.assign_split(a,v,t,60),'gateway':m.assign_split(b,v,t,60)}
        intervals=m.verify_split(frames)
        self.assertLess(intervals['train'][1],intervals['validation'][0])
        self.assertEqual(frames['motion'].split.tolist(),frames['gateway'].split.tolist())

    def test_embargo_and_exact_boundary(self):
        d=m.add_korean_time(observations());v,t,_=m.choose_boundaries(d.timestamp_kst)
        out=m.assign_split(d,v,t,60)
        row=out.loc[out.timestamp_kst.eq(v)].iloc[0]
        self.assertEqual(row.split,'excluded')
        self.assertEqual(row.split_exclusion_reason,'boundary_embargo')
        without=m.assign_split(d,v,t,0)
        self.assertEqual(without.loc[without.timestamp_kst.eq(v),'split'].iloc[0],'validation')

    def test_duplicate_group_entirely_excluded(self):
        d=observations();d=pd.concat([d,d.iloc[[20]]],ignore_index=True)
        d.loc[len(d)-1,'row_key']='fake-duplicate'
        k=m.add_korean_time(d);v,t,_=m.choose_boundaries(k.timestamp_kst)
        out=m.assign_split(k,v,t,0)
        dupe=out.loc[out.timestamp_kst.eq(k.timestamp_kst.iloc[20])]
        self.assertEqual(len(dupe),2);self.assertTrue(dupe.split.eq('excluded').all())

    def test_date_assumption_and_invalid_time_excluded(self):
        d=observations();d.loc[0,'time_date_order_status']='ambiguous_candidate_MDY'
        d.loc[1,'time_local_candidate']=pd.NaT
        k=m.add_korean_time(d);v,t,_=m.choose_boundaries(k.timestamp_kst)
        out=m.assign_split(k,v,t,0)
        self.assertEqual(out.split_exclusion_reason.iloc[0],'ambiguous_date_or_two_digit_year')
        self.assertEqual(out.split_exclusion_reason.iloc[1],'invalid_patient_or_time')

    def test_end_to_end_preserves_raw_zero_nan_and_row_accounting(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            p=Path(tmp);inp=p/'input';inp.mkdir()
            d=observations();d.loc[5,'motion_index']=np.nan
            for name in ['gateway','motion']:
                part=d.copy()
                if name=='gateway':part['device_id_candidate']='FAKE_DEVICE'
                part.to_parquet(inp/f'{name}.parquet',index=False)
            counts,config=m.prepare_learning(inp,p/'output',embargo_seconds=60)
            out=pd.read_parquet(p/'output/learning/private/motion_split_observations.parquet')
            self.assertTrue(out.motion_index.equals(d.motion_index))
            self.assertTrue(out.raw_c01.equals(d.raw_c01))
            self.assertEqual(len(out),len(d));self.assertFalse(config['imputed_values_used'])
            self.assertFalse(config['model_trained'])

    def test_reject_invalid_ratios_and_too_few_times(self):
        t=m.add_korean_time(observations(2)).timestamp_kst
        with self.assertRaises(ValueError):m.choose_boundaries(t,.9,.2)
        with self.assertRaises(ValueError):m.choose_boundaries(t)

    def test_interpolated_input_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            p=Path(tmp);inp=p/'input';inp.mkdir();d=observations()
            d['linear_imputed']=False;d.loc[1,'linear_imputed']=True
            d.to_parquet(inp/'motion.parquet',index=False)
            with self.assertRaises(ValueError):m.prepare_learning(inp,p/'output')

if __name__=='__main__':unittest.main()
