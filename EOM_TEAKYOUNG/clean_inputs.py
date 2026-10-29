"""동일값 중복 정리·충돌 격리와 움직임 중심 입력. 값 대체·절삭·scaling 없음."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

MODEL_COLUMNS = ['motion_index', 'motion_missing', 'seconds_since_last_observation',
                 'observation_history_available']


def sensor_keys(frame):
    return ['patient_id_candidate', 'timestamp_kst'] + (
        ['device_id_candidate'] if 'device_id_candidate' in frame else [])


def resolve_records(frame, sensor):
    """선택 수치가 같은 중복은 하나만 사용. 서로 다른 값은 시각 그룹 전체 격리."""
    d = frame.sort_values(['source_row', 'row_key'], kind='stable').copy()
    if sensor=='gateway' and 'device_id_candidate' not in d:
        raise ValueError('gateway 중복 판단에는 장비번호가 필요합니다.')
    keys = sensor_keys(d)
    valid = d.patient_id_candidate.notna() & d.timestamp_kst.notna()
    valid &= ~d.patient_id_candidate_format_mismatch.fillna(True)
    if sensor=='gateway':
        valid &= d.device_id_candidate.astype('string').str.strip().ne('').fillna(False)
        valid &= d.device_id_candidate.notna()
    key_valid=valid.copy()
    ambiguous=pd.Series(False,index=d.index)
    if 'time_date_order_status' in d:
        ambiguous |= d.time_date_order_status.eq('ambiguous_candidate_MDY').fillna(True)
    if 'time_two_digit_year_assumption' in d:
        ambiguous |= d.time_two_digit_year_assumption.fillna(True)
    # 해석이 불확실한 시각을 다른 기록과 같은 키라고 가정해 중복·충돌로 묶지 않는다.
    valid &= ~ambiguous
    payload = ['motion_index'] if sensor=='motion' else ['c05_numeric','c06_numeric','c08_numeric']
    if sensor=='gateway' and 'c07_unit_token_unmapped' in d:
        payload += ['c07_unit_token_unmapped']
    subset = d.loc[valid]
    # NA끼리도 같은 입력 상태로 비교한다. 원래 기호와 부가 항목은 감사 표에 보존한다.
    group = subset.groupby(keys, dropna=False, sort=False)
    first_key = group.row_key.transform('first')
    group_size = group.row_key.transform('size')
    distinct = group[payload].transform('nunique',dropna=False)
    conflict = distinct.gt(1).any(axis=1)
    duplicate_extra = subset.duplicated(keys, keep='first') & ~conflict
    action = pd.Series('invalid_key', index=d.index, dtype='string')
    action.loc[key_valid & ambiguous]='unresolved_date'
    action.loc[valid] = 'kept'
    action.loc[conflict.index[conflict]] = 'conflicting_values'
    action.loc[duplicate_extra.index[duplicate_extra]] = 'duplicate_extra'
    audit = d[['row_key','source_row']+keys].copy()
    audit['action'] = action
    audit['canonical_row_key'] = first_key.reindex(d.index)
    audit.loc[action.isin(['conflicting_values','invalid_key','unresolved_date']),'canonical_row_key'] = pd.NA
    audit['group_size'] = group_size.reindex(d.index).fillna(1).astype(int)
    canonical = d.loc[action.eq('kept')].copy()
    canonical['source_group_size'] = group_size.reindex(canonical.index).astype(int)
    assert not canonical.duplicated(keys).any()
    assert len(canonical)+int(action.ne('kept').sum())==len(frame)
    counts = {'table':sensor,'input_rows':len(frame),'canonical_rows':len(canonical),
              'duplicate_extra_rows':int(action.eq('duplicate_extra').sum()),
              'conflict_rows':int(action.eq('conflicting_values').sum()),
              'invalid_key_rows':int(action.eq('invalid_key').sum()),
              'ambiguous_date_rows':int(action.eq('unresolved_date').sum()),
              'conflict_groups':int(subset.loc[conflict,keys].drop_duplicates().shape[0])}
    return canonical, audit, counts


def fit_motion_flag(train, min_observations=20):
    """통계적으로 튀는 값의 표시 경계만 학습 표에서 계산한다. 값은 바꾸지 않는다."""
    values = pd.to_numeric(train.motion_index, errors='coerce')
    values = values.loc[np.isfinite(values.to_numpy(dtype=float,na_value=np.nan))]
    rule = {'method':'train_only_IQR_1.5_flag','finite_train_rows':len(values),
            'min_observations':min_observations,'applied':False,'lower':None,'upper':None,
            'clips_values':False,'official_sensor_range':False}
    if len(values)>=min_observations:
        q1,q3=values.quantile([.25,.75]);iqr=q3-q1
        if iqr>0:
            rule.update(applied=True,lower=float(q1-1.5*iqr),upper=float(q3+1.5*iqr))
    return rule


def make_motion_inputs(frame, rule):
    """환자·분할별 과거 관측만 사용한다. 값 채우기 없이 결측·시간 정보를 만든다."""
    d = frame.sort_values(['patient_id_candidate','split','timestamp_kst','row_key'], kind='stable').copy()
    observed = pd.to_numeric(d.motion_index, errors='coerce')
    nonfinite = observed.notna() & ~np.isfinite(observed.to_numpy(dtype=float,na_value=np.nan))
    value = observed.mask(nonfinite)
    missing = value.isna()
    d['motion_index_observed'] = observed
    d['motion_index'] = value
    d['motion_nonfinite'] = nonfinite
    d['motion_missing'] = missing
    group = [d.patient_id_candidate,d['split']]
    last_observed = d.timestamp_kst.where(~missing).groupby(group).ffill()
    d['seconds_since_last_observation'] = (d.timestamp_kst-last_observed).dt.total_seconds()
    d['observation_history_available'] = last_observed.notna()
    previous_time = d.timestamp_kst.groupby(group).shift()
    d['previous_interval_seconds'] = (d.timestamp_kst-previous_time).dt.total_seconds()
    boundary = (d.patient_id_candidate.ne(d.patient_id_candidate.shift())
                | d['split'].ne(d['split'].shift()) | d.previous_interval_seconds.ne(60))
    d['sequence_id'] = np.cumsum(boundary.to_numpy(dtype=bool))
    flag = pd.Series(False,index=d.index)
    if rule['applied']:
        flag = value.lt(rule['lower']) | value.gt(rule['upper'])
    d['motion_statistical_extreme'] = flag.fillna(False)
    d['motion_negative_review'] = value.lt(0).fillna(False)
    d['input_quality'] = np.select([nonfinite.to_numpy(dtype=bool), missing.to_numpy(dtype=bool)],
        ['nonfinite_numeric','numeric_unavailable'],default='observed_numeric')
    finite = observed.notna() & ~nonfinite
    assert np.array_equal(d.loc[finite,'motion_index'].to_numpy(),observed.loc[finite].to_numpy())
    assert d.loc[~missing,'seconds_since_last_observation'].eq(0).all()
    assert d.seconds_since_last_observation.dropna().ge(0).all()
    return d


def save_motion_inputs(frame, output_dir):
    out=Path(output_dir)
    (out/'learning/private').mkdir(parents=True,exist_ok=True)
    rule=fit_motion_flag(frame.loc[frame['split'].eq('train')])
    # 제외 행을 과거 관측으로 사용하지 않는다. 분할마다 이력도 새로 시작한다.
    used=frame.loc[frame['split'].isin(['train','validation','test'])].copy()
    prepared=make_motion_inputs(used,rule)
    counts=[]
    for split in ['train','validation','test']:
        d=prepared.loc[prepared['split'].eq(split)].sort_values(['timestamp_kst','patient_id_candidate'])
        x=d[MODEL_COLUMNS].reset_index(drop=True)
        index_columns=['row_key','patient_id_candidate','timestamp_kst','sequence_id',
            'previous_interval_seconds','motion_statistical_extreme','motion_negative_review','motion_nonfinite']
        index=d[index_columns].reset_index(drop=True)
        index.insert(0,'input_row',np.arange(len(index)))
        x.to_parquet(out/'learning/private'/f'motion_{split}_inputs.parquet',index=False)
        index.to_parquet(out/'learning/private'/f'motion_{split}_input_index.parquet',index=False)
        counts.append({'split':split,'rows':len(d),'observed_motion_rows':int((~d.motion_missing).sum()),
                       'missing_motion_rows':int(d.motion_missing.sum()),
                       'nonfinite_motion_rows':int(d.motion_nonfinite.sum()),
                       'zero_rows':int(d.motion_index.eq(0).sum()),
                       'statistical_extreme_rows':int(d.motion_statistical_extreme.sum()),
                       'first_missing_without_history':int((~d.observation_history_available).sum()),
                       'sequence_count':int(d.sequence_id.nunique())})
        assert list(x)==MODEL_COLUMNS and len(x)==len(index)
    pd.DataFrame(counts).to_csv(out/'learning/summary/motion_input_counts.csv',index=False,encoding='utf-8-sig')
    record={'selected_input_columns':MODEL_COLUMNS,'excluded_from_primary_input':[
        'gateway_channels','immobility_duration','posture','occupancy','departure','patient_id','device_id','timestamp'],
        'missing_policy':'keep_NaN_and_indicators_no_fill','outlier_policy':rule,
        'history_scope':'past_and_current_only_within_patient_and_split',
        'sequence_policy':'break_on_patient_split_change_or_interval_not_60s',
        'values_imputed':False,'values_clipped':False,'scaler_fitted':False,'model_trained':False}
    (out/'learning/summary/motion_input_policy.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    return pd.DataFrame(counts),record
