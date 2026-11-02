"""저장된 실제 결과를 별도로 검사한다. 상세 자료는 로컬에만 둔다."""
from pathlib import Path
import argparse
import json
import hashlib
import numpy as np
import pandas as pd


def verify(out):
    out=Path(out)
    signals=pd.read_parquet(out/'private/aligned_filtered_signals.parquet')
    manifest=json.loads((out/'private/input_manifest.json').read_text())
    checks={}
    checks['source_hashes_unchanged']=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v for p,v in manifest.items())
    checks['time_grid_unique']=not signals.duplicated(['session_id','channel','timestamp']).any()
    checks['no_filter_at_missing_observation']=signals.loc[signals.raw.isna(),['ma3','ma5','median3']].isna().all().all().item()
    checks['single_patient_split_device_unit_per_session']=signals.groupby('session_id')[['patient_id','device_id','split','unit_token']].nunique(dropna=False).le(1).all().all().item()
    # 원래 timestamp가 모두 분 경계인 이번 실행에서 수치가 바뀌지 않았는지 row key로 검사.
    preserved=True
    for sensor in ['motion','gateway']:
        source=pd.concat([pd.read_parquet(p) for p in manifest if Path(p).name.startswith(sensor+'_')])
        for channel in (['motion_index'] if sensor=='motion' else ['c05_numeric','c06_numeric','c08_numeric']):
            actual=signals.loc[signals.sensor.eq(sensor)&signals.channel.eq(channel)&signals.record_count.gt(0)]
            expected=source.set_index('row_key').loc[actual.source_rows,channel].to_numpy(float,na_value=np.nan)
            preserved &= np.allclose(actual.raw.to_numpy(float),expected,equal_nan=True)
    checks['raw_observations_and_zero_preserved']=bool(preserved)
    motion=signals.loc[signals.sensor.eq('motion')]
    lookup={sid:g.sort_values('timestamp').reset_index(drop=True) for sid,g in motion.groupby('session_id')}
    params=json.loads((out/'summary/scaler.json').read_text())
    scalers_ok=True
    for name in ['raw','ma3']:
        train=motion.loc[motion.split.eq('train'),name].dropna().to_numpy(float)
        q1,q3=np.quantile(train,[.25,.75])
        scalers_ok &= np.isclose(params[name]['median'],np.median(train)) and np.isclose(params[name]['iqr'],q3-q1)
    checks['scaler_matches_train_only']=bool(scalers_ok)
    shape_ok=coverage_ok=windows_ok=mask_ok=causal_ok=True
    counts={}
    for split in ['train','validation','test']:
        pack=np.load(out/'private'/f'motion_{split}_sequences.npz')
        index=pd.read_parquet(out/'private'/f'motion_{split}_window_index.parquet')
        X,raw,ma=pack['X'],pack['raw'],pack['ma3']
        counts[split]=len(X)
        shape_ok &= X.shape==(len(index),15,6) and np.isfinite(X).all()
        mask_ok &= np.array_equal(X[:,:,2].astype(bool),~np.isfinite(raw))
        mask_ok &= np.array_equal(X[:,:,3].astype(bool),~np.isfinite(ma))
        mask_ok &= np.all(X[:,:,0][~np.isfinite(raw)]==0) and np.all(X[:,:,1][~np.isfinite(ma)]==0)
        coverage_ok &= np.all(np.isfinite(raw).mean(axis=1)>=.8)
        missing=~np.isfinite(raw)
        coverage_ok &= not (missing[:,1:]&missing[:,:-1]).any()
        for i,row in enumerate(index.itertuples()):
            g=lookup[row.session_id]
            w=g.loc[g.timestamp.between(row.window_start,row.window_end)]
            windows_ok &= len(w)==15 and w.split.eq(split).all() and w.patient_id.eq(row.patient_id).all()
            windows_ok &= w.timestamp.diff().dropna().dt.total_seconds().eq(60).all()
            windows_ok &= np.allclose(raw[i],w.raw,equal_nan=True) and np.allclose(ma[i],w.ma3,equal_nan=True)
    # 구간 시작을 포함해 독립적인 numpy 계산으로 과거 값만 썼는지 확인한다.
    for _,g in list(lookup.items())[::max(1,len(lookup)//50)]:
        raw=g.raw.to_numpy(float)
        for n,col in [(3,'ma3'),(5,'ma5'),(3,'median3')]:
            expected=np.full(len(raw),np.nan)
            for i in range(n-1,len(raw)):
                w=raw[i-n+1:i+1]
                if np.isfinite(w).all():expected[i]=np.median(w) if col=='median3' else np.mean(w)
            causal_ok &= np.allclose(expected,g[col],atol=1e-12,equal_nan=True)
    checks.update(finite_fixed_shape=bool(shape_ok),window_source_and_split_match=bool(windows_ok),
                  coverage_and_missing_run_rules=bool(coverage_ok),placeholder_masks_match=bool(mask_ok),
                  independent_past_only_filter_calculation=bool(causal_ok))
    report={'status':'PASSED' if all(checks.values()) else 'FAILED','checks':checks,'window_counts':counts,
            'clinical_denoising_accuracy_verified':False,'browser_execution_verified_by_this_script':False}
    (out/'summary/independent_validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    assert all(checks.values()),report
    print(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--result-dir',type=Path,required=True);a=p.parse_args();verify(a.result_dir)
