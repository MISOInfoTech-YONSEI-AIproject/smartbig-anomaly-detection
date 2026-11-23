"""Audit teammate arrays, preserve preprocessing, and attach next-minute motion targets."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd

from paths import OUT,ROOT,SOURCE
SRC=SOURCE
ARR=SRC/'results/model_input_preparation/latest'
def main():
    (OUT/'data').mkdir(parents=True,exist_ok=True)
    source=pd.read_parquet(SRC/'results/sequence_input_checks/latest/sequence_checked_dataset.parquet')
    source=source.sort_values(['patient_id','timestamp'],kind='stable').reset_index(drop=True)
    config=json.loads((ARR/'normalization_config.json').read_text())
    features=config['feature_columns'];params={r['feature']:r for r in config['parameters']}
    centers=np.array([params[f]['center'] for f in features]);scales=np.array([params[f]['scale'] for f in features])
    checks={};stats={};id_lookup=pd.Index(source.row_id)
    def check(name,v):
        checks[name]=bool(v)
        if not v:raise AssertionError(name)
    check('row_ids_unique',id_lookup.is_unique)
    check('labels_all_unknown',source.risk_label.eq(-1).all() and source.label_mask.eq(0).all())
    for key in ['patient_id','device_id','split_group_id']:
        check(key+'_split_isolation',source.dropna(subset=[key]).groupby(key).split.nunique().eq(1).all())
    fit=pd.read_csv(ARR/'normalization_fit_rows.csv')
    fit_pos=id_lookup.get_indexer(fit.row_id)
    check('scaler_fit_rows_exist_unique_train',np.all(fit_pos>=0) and len(np.unique(fit_pos))==len(fit_pos) and source.iloc[fit_pos].split.eq('train').all())
    for f in config['continuous_features']:
        values=source.iloc[fit_pos].loc[lambda d:d[f+'_mask'].eq(1),f].to_numpy(float)
        check('train_only_center_'+f,np.isclose(values.mean(),params[f]['center'],rtol=1e-12,atol=1e-12))
        check('train_only_scale_'+f,np.isclose(values.std(),params[f]['scale'],rtol=1e-12,atol=1e-12))
    for split in ['train','validation','test']:
        with np.load(ARR/f'{split}_arrays.npz',allow_pickle=False) as z:
            a={k:z[k] for k in z.files}
        X=a['X'];mask=a['feature_mask'];rows=id_lookup.get_indexer(a['row_ids'].ravel()).reshape(X.shape[:2])
        check(split+'_feature_order',a['feature_names'].tolist()==features)
        check(split+'_shape',X.shape[1:]==(30,13) and mask.shape==X.shape)
        check(split+'_row_ids',np.all(rows>=0) and len(np.unique(rows))==rows.size)
        flat=source.iloc[rows.ravel()]
        check(split+'_split',flat.split.eq(split).all())
        expected_mask=flat[[f+'_mask' for f in features]].to_numpy(bool).reshape(X.shape)
        expected_values=((flat[features].to_numpy(float)-centers)/scales).reshape(X.shape)
        expected=np.where(expected_mask,expected_values,0).astype(np.float32)
        check(split+'_mask_matches_source',np.array_equal(mask,expected_mask))
        check(split+'_values_match_scaler_and_source',np.array_equal(X,expected))
        check(split+'_zero_placeholder',np.isfinite(X).all() and np.all(X[~mask]==0))
        check(split+'_labels_not_invented',np.all(a['y']==-1) and not a['label_mask'].any())
        check(split+'_contiguous_rows',np.all(np.diff(rows,axis=1)==1))
        stamps=pd.to_datetime(flat.timestamp,utc=True).astype('int64').to_numpy().reshape(rows.shape)
        check(split+'_minute_steps',np.all(np.diff(stamps,axis=1)==60_000_000_000))
        last=rows[:,-1];nxt=np.minimum(last+1,len(source)-1)
        same=(last+1<len(source)) & (source.patient_id.to_numpy()[last]==source.patient_id.to_numpy()[nxt])
        same &= source.sequence_id.to_numpy()[last]==source.sequence_id.to_numpy()[nxt]
        same &= source.split.to_numpy()[last]==source.split.to_numpy()[nxt]
        same &= (source.timestamp.astype('int64').to_numpy()[nxt]-source.timestamp.astype('int64').to_numpy()[last])==60_000_000_000
        target_valid=same & source.motion_index_mask.to_numpy()[nxt].astype(bool) & np.isfinite(source.motion_index.to_numpy(float)[nxt])
        take=np.flatnonzero(target_valid);targets=nxt[take]
        raw_y=source.motion_index.to_numpy(float)[targets]
        y=(raw_y-centers[0])/scales[0]
        raw_x=np.where(mask[take],X[take].astype(float)*scales+centers,np.nan).astype(np.float32)
        np.savez_compressed(OUT/'data'/f'{split}_forecast.npz',X=X[take],feature_mask=mask[take],
            raw_X=raw_x,y=y.astype(np.float32),raw_y=raw_y.astype(np.float32),
            window_ids=a['window_ids'][take],patient_ids=source.patient_id.to_numpy()[targets].astype(str),
            target_row_ids=source.row_id.to_numpy()[targets].astype(str),
            target_timestamps=source.timestamp.astype(str).to_numpy()[targets].astype(str),
            context_row_ids=a['row_ids'][take],feature_names=np.array(features))
        status=np.where(~same,'no_next_observation_in_sequence',np.where(~target_valid,'next_motion_unobserved','eligible'))
        pd.DataFrame({'window_id':a['window_ids'],'status':status}).to_csv(OUT/'data'/f'{split}_eligibility.csv',index=False)
        check(split+'_target_outside_context',np.all(targets>rows[take,-1]))
        stats[split]={'original_selected_windows':len(X),'no_next_in_sequence':int((~same).sum()),
                      'unobserved_target':int((same&~target_valid).sum()),'forecast_windows':len(take),
                      'patients':int(source.iloc[targets].patient_id.nunique()),'input_shape':list(X[take].shape)}
    protocol={'purpose':'next-minute motion prediction; absolute error is anomaly candidate score, not clinical risk',
              'source_commit':json.loads((ROOT/'results/source_manifest.json').read_text())['commit'],
              'features':features,'context_length':30,'prediction_length':1,'selection':'existing criterion_2_passed; never filter by target value',
              'target':'next observed motion_index within same patient/sequence/split, exactly +60 sec',
              'normalization':'reuse teammate selected-train-only external standardizer; HF internal scaling disabled for neural models',
              'mask_adapter':'13 standardized values + 13 validity flags; invalid positions sanitized before all calls',
              'metric_selection':'validation RMSE; MAE secondary; held-out test reported only after configuration/seed selection',
              'seeds':[7,17,37],'max_epochs':20,'early_stopping_patience':4,'learning_rate':0.001,
              'batch_size':64,'neural_loss':'MSE on observed future motion only','risk_label_used':False,
              'clinical_precision_recall_f1':'unavailable without independently reviewed labels',
              'stats':stats,'checks':checks,'passed':sum(checks.values()),
              'source_array_sha256':{s:hashlib.sha256((ARR/f'{s}_arrays.npz').read_bytes()).hexdigest() for s in stats}}
    (OUT/'data_audit.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    (OUT/'normalization_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2))
    print(json.dumps({'stats':stats,'passed':sum(checks.values())},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
