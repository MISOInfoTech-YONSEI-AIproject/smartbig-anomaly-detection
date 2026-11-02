"""미래 참조·공백 압축·단위 혼합을 방지하는 동작 검사. 가상 자료만 사용."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from signal_processing import regularize, filter_signal, build_sequences, max_missing_run

CFG=json.loads(Path(__file__).with_name('signal_config.json').read_text())


def sample(n=40, sensor='motion'):
    d=pd.DataFrame({'patient_id_candidate':['example']*n, 'split':['train']*n,
                    'timestamp_kst':pd.date_range('2026-06-01',periods=n,freq='min',tz='Asia/Seoul'),
                    'row_key':[f'row{i}' for i in range(n)], 'motion_index':np.arange(n,dtype=float)})
    if sensor=='gateway':
        d['device_id_candidate']='device_example';d['c07_unit_token_unmapped']='unit_A'
        for c in ['c05_numeric','c06_numeric','c08_numeric']:d[c]=np.arange(n,dtype=float)
    return d


class SignalTests(unittest.TestCase):
    def test_ma_and_median_known_values(self):
        d=filter_signal([0,0,9,0,0])
        self.assertEqual(d.ma3.iloc[2],3);self.assertEqual(d.median3.iloc[2],0)
        self.assertTrue(d.ma3.iloc[:2].isna().all())

    def test_future_change_cannot_change_past(self):
        a=sample();b=a.copy();b.loc[20:,'motion_index']=10000
        x,_=regularize(a,'motion',CFG);y,_=regularize(b,'motion',CFG)
        pd.testing.assert_frame_equal(x.iloc[:20],y.iloc[:20])

    def test_missing_not_filled_or_bridged_by_filter(self):
        a=sample();a.loc[5,'motion_index']=np.nan
        d,_=regularize(a,'motion',CFG)
        self.assertTrue(d.loc[5:7,'ma3'].isna().all());self.assertEqual(d.age_seconds.iloc[5],60)

    def test_inserted_time_preserves_gap(self):
        d,_=regularize(sample().drop(index=5),'motion',CFG)
        self.assertEqual(len(d),40);self.assertTrue(pd.isna(d.raw.iloc[5]));self.assertEqual(d.record_count.iloc[5],0)

    def test_long_gap_breaks_session(self):
        a=sample();a.loc[20:,'timestamp_kst']+=pd.Timedelta(hours=1)
        d,_=regularize(a,'motion',CFG)
        self.assertEqual(d.session_id.nunique(),2);self.assertEqual(len(d),40)
        self.assertTrue(d.ma3.iloc[20:22].isna().all())

    def test_patient_split_device_unit_boundaries(self):
        for column,value in [('patient_id_candidate','other'),('split','test'),('device_id_candidate','other_device'),('c07_unit_token_unmapped','unit_B')]:
            a=sample(sensor='gateway');a.loc[20:,column]=value
            d,_=regularize(a,'gateway',CFG)
            self.assertEqual(d.session_id.nunique(),2)
            for _,g in d.groupby(['session_id','channel']):self.assertTrue(g.ma3.iloc[:2].isna().all())

    def test_bin_end_uses_no_future_observation(self):
        a=sample(3);a['timestamp_kst']+=pd.Timedelta(seconds=20)
        d,_=regularize(a,'motion',CFG)
        self.assertTrue((d.timestamp.to_numpy()>=a.timestamp_kst.to_numpy()).all())
        self.assertEqual(d.timestamp.iloc[0].minute,1)

    def test_zero_is_retained(self):
        a=sample();before=a.copy(deep=True);d,_=regularize(a,'motion',CFG)
        self.assertEqual(d.raw.iloc[0],0);pd.testing.assert_frame_equal(a,before)

    def test_scaler_train_only_and_array_shape(self):
        parts=[]
        for split in ['train','validation','test']:
            a=sample();a['split']=split
            if split!='train':a['motion_index']+=1000
            parts.append(a)
        d,_=regularize(pd.concat(parts),'motion',CFG)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            out=Path(tmp)
            for folder in ['private','summary']:(out/folder).mkdir()
            counts,packs=build_sequences(d,CFG,out)
            params=json.loads((out/'summary/scaler.json').read_text())
            self.assertEqual(params['raw']['median'],19.5)
            self.assertTrue(all(x.shape[1:]==(15,6) for x in packs.values()))
            self.assertTrue(all(np.isfinite(x).all() for x in packs.values()))
            self.assertTrue(counts.accepted_windows.gt(0).all())

    def test_missing_run(self):
        self.assertEqual(max_missing_run([False,True,True,False,True]),2)


if __name__=='__main__':unittest.main()
