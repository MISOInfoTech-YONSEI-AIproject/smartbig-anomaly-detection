import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from preprocess import DEFAULT,parse_dates,interpolate_motion,guarded_asof,normalize

class PipelineTests(unittest.TestCase):
    def motion(self,values=(0.,None,1.),seconds=(0,60,120),patients=('P00001',)*3):
        n=len(values)
        return pd.DataFrame({'_row_id':[f'motion:{i+2}' for i in range(n)],'_source_row':range(2,n+2),
            '환자번호':patients,'측정일시':pd.Timestamp('2026-06-01',tz='Asia/Seoul')+pd.to_timedelta(seconds,unit='s'),
            '움직임지수':pd.Series(values,dtype='Float64'),'자세':['SUPINE']*n,'재실':['1']*n,'이탈':['0']*n})
    def fill(self,d):return interpolate_motion(d,pd.DataFrame({'움직임지수':False},index=d.index),120)
    def test_date_formats_and_failure(self):
        s=pd.Series(['202606030058','2026-06-03 00:58:00 KST','06/03/2026 00:58','bad'],dtype='string')
        p=parse_dates(s,DEFAULT);self.assertEqual(p.iloc[0],p.iloc[1]);self.assertEqual(p.iloc[0],p.iloc[2]);self.assertTrue(pd.isna(p.iloc[3]))
    def test_single_gap_and_zero_preserved(self):
        d=self.motion();v,a=self.fill(d);self.assertEqual(v.at[1,'움직임지수'],.5);self.assertEqual(v.at[0,'움직임지수'],0);self.assertEqual(len(a),1);self.assertTrue(pd.isna(d.at[1,'움직임지수']))
    def test_never_cross_patient(self):
        d=self.motion(patients=('P00001','P00002','P00002'));v,a=self.fill(d);self.assertTrue(pd.isna(v.at[1,'움직임지수']));self.assertEqual(len(a),0)
    def test_long_span_blocked(self):
        v,a=self.fill(self.motion(seconds=(0,60,180)));self.assertEqual(len(a),0)
    def test_state_change_blocked(self):
        d=self.motion();d.at[2,'재실']='0';self.assertEqual(len(self.fill(d)[1]),0)
    def test_multi_gap_not_partially_filled(self):
        d=self.motion(values=(0.,None,None,1.),seconds=(0,30,60,90),patients=('P00001',)*4);self.assertEqual(len(self.fill(d)[1]),0)
    def test_duplicate_time_blocks_fill(self):
        d=self.motion(seconds=(0,0,60));self.assertEqual(len(self.fill(d)[1]),0)
    def test_absent_context_never_imputed(self):
        d=self.motion();d['재실']='0';self.assertEqual(len(self.fill(d)[1]),0)
    def test_exit_context_never_imputed(self):
        d=self.motion();d['이탈']='1';self.assertEqual(len(self.fill(d)[1]),0)
    def test_unknown_posture_never_imputed(self):
        d=self.motion();d['자세']='1';self.assertEqual(len(self.fill(d)[1]),0)
    def test_endpoint_candidate_blocks_imputation(self):
        d=self.motion();f=pd.DataFrame({'움직임지수':[True,False,False]});self.assertEqual(len(interpolate_motion(d,f,120)[1]),0)
    def test_masking_is_reproducible_and_nonadjacent(self):
        from quality_review import mask_observations
        d=self.motion(values=tuple(range(30)),seconds=tuple(range(0,1800,60)),patients=('P00001',)*30)
        a=mask_observations(d,42);self.assertTrue(a.equals(mask_observations(d,42)))
        self.assertTrue(all(abs(x-y)>1 for x in a for y in a if x!=y))
    def test_no_future_join(self):
        t=pd.Timestamp('2026-06-01');left=pd.DataFrame({'pid':['a','b'],'time':[t,t]});right=pd.DataFrame({'pid':['a','b'],'right_time':[t-pd.Timedelta('30s'),t+pd.Timedelta('30s')],'v':[1,2]})
        m=guarded_asof(left,right,['pid'],'time','right_time','60s');self.assertEqual(m.loc[m.pid=='a','v'].iloc[0],1);self.assertTrue(m.loc[m.pid=='b','v'].isna().all())
    def test_ambiguous_right_key_excluded(self):
        t=pd.Timestamp('2026-06-01');l=pd.DataFrame({'pid':['a'],'time':[t]});r=pd.DataFrame({'pid':['a','a'],'rt':[t,t],'v':[1,2]})
        m=guarded_asof(l,r,['pid'],'time','rt','60s');self.assertTrue(m.v.isna().all());self.assertEqual(len(m),1)
    def test_ambiguous_key_does_not_fall_back_to_previous(self):
        t=pd.Timestamp('2026-06-01');l=pd.DataFrame({'pid':['a'],'time':[t]})
        r=pd.DataFrame({'pid':['a','a','a'],'rt':[t-pd.Timedelta('30s'),t,t],'v':[9,1,2]})
        m=guarded_asof(l,r,['pid'],'time','rt','60s');self.assertTrue(m.v.isna().all());self.assertTrue(m._right_key_ambiguous.all())
    def test_invalid_numeric_audited_raw_kept(self):
        d=pd.DataFrame({'_row_id':['patients:1'],'_source_row':[1],'환자번호':['P00001'],'나이':['wrong'],'입원일':['2026-06-01']})
        c,a,f=normalize({'patients':d},DEFAULT);self.assertTrue(pd.isna(c['patients'].at[0,'나이']));self.assertEqual(d.at[0,'나이'],'wrong');self.assertIn('numeric_parse_failed',f.reason.tolist())

if __name__=='__main__':unittest.main()
