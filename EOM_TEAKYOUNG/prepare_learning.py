"""한국 시간 적용과 시각 기준 학습·검증·평가 분리. 보간·학습은 수행하지 않는다."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from clean_inputs import resolve_records,save_motion_inputs,sensor_keys

TIMEZONE = 'Asia/Seoul'
SPLITS = ['train', 'validation', 'test']


def as_kst(series):
    """시간대 없는 시각은 KST로 해석. 이미 시간대가 있으면 같은 순간을 KST로 표시."""
    times = pd.DatetimeIndex(pd.to_datetime(series, errors='raise'))
    times = times.tz_localize(TIMEZONE) if times.tz is None else times.tz_convert(TIMEZONE)
    return pd.Series(times, index=series.index)


def add_korean_time(frame):
    d = frame.copy()
    d['timestamp_kst'] = as_kst(d.time_local_candidate)
    d['timestamp_utc'] = d.timestamp_kst.dt.tz_convert('UTC')
    explicit = d.time_zone_evidence.eq('KST_explicit_in_source')
    d['timezone_applied'] = TIMEZONE
    d['timezone_policy'] = np.where(explicit, 'KST_explicit_in_source', 'KST_assumed_by_user_request')
    d.loc[d.timestamp_kst.isna(), 'timezone_policy'] = 'time_unparsed'
    d['timezone_officially_confirmed'] = False
    if 'ended_at_local_candidate' in d:
        d['ended_at_kst'] = as_kst(d.ended_at_local_candidate)
    assert d.time_local_candidate.equals(frame.time_local_candidate)
    source_times = pd.DatetimeIndex(pd.to_datetime(frame.time_local_candidate))
    if source_times.tz is None:
        assert pd.DatetimeIndex(d.timestamp_kst).tz_localize(None).equals(source_times)
    else:
        assert pd.DatetimeIndex(d.timestamp_utc).equals(source_times.tz_convert('UTC'))
    return d


def eligibility(frame):
    """날짜 해석이 모호하거나 중복된 기록은 학습용에서 제외하고 원문 표에는 남긴다."""
    reason = pd.Series('', index=frame.index, dtype='string')
    bad_key = (frame.patient_id_candidate.isna() | frame.timestamp_kst.isna()
               | frame.patient_id_candidate_format_mismatch.fillna(True))
    reason.loc[bad_key] = 'invalid_patient_or_time'
    ambiguous = (frame.time_date_order_status.eq('ambiguous_candidate_MDY')
                 | frame.time_two_digit_year_assumption.fillna(True))
    reason.loc[reason.eq('') & ambiguous] = 'ambiguous_date_or_two_digit_year'
    duplicate = frame.duplicated(sensor_keys(frame), keep=False)
    reason.loc[reason.eq('') & duplicate] = 'duplicate_patient_time'
    return reason


def choose_boundaries(timestamps, train_fraction=.6, validation_fraction=.2):
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1
            and train_fraction + validation_fraction < 1):
        raise ValueError('학습·검증·평가 비율이 모두 0보다 크고 합계가 1이 되도록 지정하세요.')
    unique = pd.DatetimeIndex(timestamps.dropna().unique()).sort_values()
    first = int(len(unique)*train_fraction)
    second = int(len(unique)*(train_fraction+validation_fraction))
    if not (0 < first < second < len(unique)):
        raise ValueError('시간순 분리에 필요한 서로 다른 관측 시각이 부족합니다.')
    return unique[first], unique[second], len(unique)


def assign_split(frame, validation_start, test_start, embargo_seconds=180):
    if embargo_seconds < 0 or validation_start >= test_start:
        raise ValueError('분할 경계와 제외할 시간을 확인하세요.')
    d = frame.copy()
    reason = eligibility(d)
    t = d.timestamp_kst
    partition = pd.Series('test', index=d.index, dtype='string')
    partition.loc[t < test_start] = 'validation'
    partition.loc[t < validation_start] = 'train'
    margin = pd.Timedelta(seconds=embargo_seconds)
    boundary = ((t.ge(validation_start-margin) & t.lt(validation_start+margin))
                | (t.ge(test_start-margin) & t.lt(test_start+margin)))
    reason.loc[reason.eq('') & boundary] = 'boundary_embargo'
    d['split'] = partition.where(reason.eq(''), 'excluded')
    d['split_exclusion_reason'] = reason
    return d


def verify_split(frames):
    combined = pd.concat([d.loc[d.split.isin(SPLITS), ['patient_id_candidate', 'timestamp_kst', 'split']]
                          for d in frames.values()], ignore_index=True)
    if combined.empty:
        raise ValueError('분리 후 사용할 수 있는 관측이 없습니다.')
    # 같은 시각은 sensor나 환자가 달라도 같은 구간으로 배정한다.
    assert combined.groupby('timestamp_kst').split.nunique().le(1).all()
    assert combined.groupby(['patient_id_candidate', 'timestamp_kst']).split.nunique().le(1).all()
    intervals = {}
    for split in SPLITS:
        part = combined.loc[combined.split.eq(split), 'timestamp_kst']
        if part.empty:
            raise ValueError(f'{split}이 비었습니다. 분할 비율이나 경계 제외 시간을 확인하세요.')
        intervals[split] = (part.min(), part.max())
    assert intervals['train'][1] < intervals['validation'][0]
    assert intervals['validation'][1] < intervals['test'][0]
    for d in frames.values():
        assigned = d.loc[d.split.isin(SPLITS)]
        assert not assigned.duplicated(sensor_keys(assigned)).any()
        assert d.row_key.is_unique
    return intervals


def prepare_learning(data_dir, output_dir, train_fraction=.6, validation_fraction=.2, embargo_seconds=180):
    data_dir, out = Path(data_dir), Path(output_dir)
    for name in ['kst', 'learning/private', 'learning/summary', 'learning/figures', 'learning/docs']:
        (out/name).mkdir(parents=True, exist_ok=True)
    inputs = sorted(data_dir.glob('*.parquet'))
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    localized = {}
    timezone_counts = []
    for path in inputs:
        d = pd.read_parquet(path)
        if 'time_local_candidate' not in d:
            continue
        for flag in ['linear_imputed', 'hold_imputed']:
            if flag in d and d[flag].any():
                raise ValueError('보간 실험 결과를 학습용 원본으로 사용할 수 없습니다.')
        k = add_korean_time(d)
        assert len(k) == len(d) and k.row_key.equals(d.row_key)
        raw = [c for c in d if c.startswith('raw_c')]
        assert k[raw].equals(d[raw])
        k.to_parquet(out/'kst'/path.name, index=False)
        localized[path.stem] = k
        for policy, count in k.timezone_policy.value_counts().items():
            timezone_counts.append({'table':path.stem, 'policy':policy, 'rows':int(count)})
    if not {'gateway','motion'} <= set(localized):
        raise ValueError('gateway와 motion 원문 보존 표가 필요합니다.')
    audit_path = data_dir.parent/'audit/time_interpretation_by_field.parquet'
    if audit_path.exists():
        time_audit = pd.read_parquet(audit_path)
        time_audit['timestamp_kst'] = as_kst(time_audit.local_candidate)
        time_audit['timestamp_utc'] = time_audit.timestamp_kst.dt.tz_convert('UTC')
        time_audit['timezone_policy'] = np.where(time_audit.timezone_evidence.eq('KST_explicit_in_source'),
            'KST_explicit_in_source', 'KST_assumed_by_user_request')
        time_audit.loc[time_audit.timestamp_kst.isna(),'timezone_policy'] = 'time_unparsed'
        time_audit.to_parquet(out/'kst/time_fields_audit.parquet',index=False)
    canonical={};cleaning_counts=[]
    for name in ['gateway','motion']:
        canonical[name],audit,metrics=resolve_records(localized[name],name)
        audit.to_csv(out/'learning/private'/f'{name}_cleaning_audit.csv',index=False,encoding='utf-8-sig')
        canonical[name].to_parquet(out/'learning/private'/f'{name}_canonical_observations.parquet',index=False)
        cleaning_counts.append(metrics)
    pd.DataFrame(cleaning_counts).to_csv(out/'learning/summary/cleaning_counts.csv',index=False,encoding='utf-8-sig')
    timestamps = pd.concat([d.loc[eligibility(d).eq(''), 'timestamp_kst'] for d in canonical.values()])
    val_start, test_start, unique_count = choose_boundaries(timestamps, train_fraction, validation_fraction)
    frames = {name:assign_split(canonical[name],val_start,test_start,embargo_seconds)
              for name in ['gateway','motion']}
    intervals = verify_split(frames)
    counts, exclusions = [], []
    for name,d in frames.items():
        # 원문 보존 표와 분할 기록은 개인 환경에만 저장한다.
        d.to_parquet(out/'learning/private'/f'{name}_split_observations.parquet', index=False)
        d[['row_key','source_row','patient_id_candidate','timestamp_kst','split','split_exclusion_reason']].to_csv(
            out/'learning/private'/f'{name}_split_index.csv', index=False, encoding='utf-8-sig')
        numeric = ['motion_index'] if name=='motion' else ['c05_numeric','c06_numeric','c08_numeric']
        for split in SPLITS:
            part = d.loc[d.split.eq(split)].sort_values(['timestamp_kst','patient_id_candidate'])
            part.to_parquet(out/'learning/private'/f'{name}_{split}.parquet', index=False)
            counts.append({'table':name,'split':split,'rows':len(part),'patients':int(part.patient_id_candidate.nunique()),
                           'numeric_complete_rows':int(part[numeric].notna().all(axis=1).sum()),
                           'start_kst':str(part.timestamp_kst.min()),'end_kst':str(part.timestamp_kst.max())})
        for reason,count in d.loc[d.split.eq('excluded'),'split_exclusion_reason'].value_counts().items():
            exclusions.append({'table':name,'reason':reason,'rows':int(count)})
        assert sum(x['rows'] for x in counts if x['table']==name)+int(d.split.eq('excluded').sum())==len(d)
        # 원래 수치와 NaN까지 그대로 유지하는지 원본 행 키로 재확인.
        original = canonical[name].set_index('row_key')
        restored = d.set_index('row_key')
        assert original[numeric].equals(restored[numeric])
    pd.DataFrame(counts).to_csv(out/'learning/summary/split_counts.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(exclusions).to_csv(out/'learning/summary/split_exclusions.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(timezone_counts).to_csv(out/'learning/summary/timezone_counts.csv',index=False,encoding='utf-8-sig')
    overlaps = []
    for name,d in frames.items():
        sets = {s:set(d.loc[d.split.eq(s),'patient_id_candidate']) for s in SPLITS}
        for a,b in [('train','validation'),('train','test'),('validation','test')]:
            overlaps.append({'table':name,'split_a':a,'split_b':b,'shared_patients':len(sets[a]&sets[b])})
    pd.DataFrame(overlaps).to_csv(out/'learning/summary/patient_overlap.csv',index=False,encoding='utf-8-sig')
    input_counts,input_policy=save_motion_inputs(frames['motion'],out)
    config = {'timezone':TIMEZONE,'unstated_timezone':'assumed_KST_by_user_request',
              'official_timezone_definition_confirmed':False,'date_order_assumption_resolved':False,
              'train_fraction_of_unique_timestamps':train_fraction,'validation_fraction_of_unique_timestamps':validation_fraction,
              'test_fraction_of_unique_timestamps':round(1-train_fraction-validation_fraction,10),
              'boundary_embargo_seconds_each_side':embargo_seconds,'validation_start_kst':val_start.isoformat(),
              'test_start_kst':test_start.isoformat(),'eligible_unique_timestamps':unique_count,
              'ambiguous_dates_excluded_from_learning':True,
              'duplicate_policy':'same_selected_values_keep_one_conflicting_group_quarantine',
              'gateway_is_primary_model_input':False,'primary_model_input':'motion_index_and_missing_history',
              'imputed_values_used':False,'scaling_fitted':False,'features_generated':True,
              'generated_feature_scope':'missing_and_past_observation_indicators_only',
              'window_statistics_generated':False,'model_trained':False,
              'labels_attached':False,'purpose':'clean_motion_input_and_chronological_split_not_clinical_evaluation'}
    validation = {'status':'local_kst_split_verified','same_timestamp_single_split':True,
                  'same_patient_timestamp_single_split':True,'strict_time_order':True,'row_accounting':True,
                  'retained_raw_values_and_zero_unchanged':True,'source_parquets_unchanged':True,
                  'duplicate_and_conflict_rows_audited':True,'primary_input_motion_only':True,
                  'outlier_flag_fitted_on_train_only':True,'no_missing_value_fill':True,
                  'all_parsed_times_have_kst_and_utc':True,'model_evaluation_performed':False,
                  'new_colab_end_to_end_verified':False}
    for p in inputs:assert hashlib.sha256(p.read_bytes()).hexdigest()==hashes[p.name]
    for name,record in [('split_config.json',config),('split_validation.json',validation)]:
        (out/'learning/summary'/name).write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    data = pd.DataFrame(counts)
    fig,ax=plt.subplots(figsize=(10,4))
    pivot = data.pivot(index='table',columns='split',values='rows').reindex(columns=SPLITS)
    pivot.plot.bar(ax=ax,rot=0,color=['#3974a8','#df9c36','#55a38a'])
    ax.set(xlabel='sensor',ylabel='observation rows',title='Chronological train / validation / test split')
    fig.tight_layout();fig.savefig(out/'learning/figures/16_temporal_split.png',dpi=140);plt.close(fig)
    text=f'''# 한국 시간 적용과 학습·검증·평가 데이터 분리

시간대 없는 시각을 한국 시간(Asia/Seoul, UTC+9)으로 해석했습니다. 시각에 9시간을 더한 것이 아니라 기존 시계 표시에 시간대를 붙인 것입니다. KST가 명시된 행과 이번 요청으로 KST를 가정한 행을 구분했습니다. 공식 시간대·측정/수신 시각의 의미와 모호한 날짜 형식은 아직 기업 확인이 필요합니다.

## 만들어진 결과

기존 원문 보존 표는 cleaned/에 남기고 한국 시간 표는 kst/에 만들었습니다. timestamp_kst가 이후 분할에 쓰는 시각이며 timestamp_utc도 함께 저장했습니다. 기존 time_local_candidate는 변환 전 기록 추적용입니다. 판정 종료 시각도 ended_at_kst로 저장했습니다. 원본별 시각 감사 기록이 있으면 gateway c11 등 보조 시간 열도 kst/time_fields_audit.parquet에서 같은 규칙으로 변환합니다.

학습·검증·평가는 사용 가능한 두 sensor의 고유 관측 시각을 정렬해 앞 {train_fraction:.0%}, 다음 {validation_fraction:.0%}, 마지막 {1-train_fraction-validation_fraction:.0%}로 나눴습니다. 행 수나 환자 수의 비율이 정확히 같다는 뜻은 아닙니다. 검증 시작 경계는 {val_start.isoformat()}, 평가 시작 경계는 {test_start.isoformat()}입니다. 같은 시각의 기록은 sensor와 환자가 달라도 같은 구간에 배정했습니다.

## 섞이지 않도록 한 처리

중복은 사용할 값이 같으면 한 건을 남기고 초과 행을 제외했으며, 값이 다르면 해당 sensor 키의 그룹을 격리했습니다. motion 키는 환자·시각, gateway 키는 환자·장비·시각입니다. gateway는 비교 수치와 단위처럼 보이는 표기도 함께 비교하지만 주 모델 입력으로 쓰지 않습니다. 날짜의 월/일 순서·두 자리 연도가 모호하거나 키가 잘못된 행, 경계 앞뒤 {embargo_seconds}초도 학습용에서 제외했습니다. 원본 보존 표에는 모든 기록을 남기고 제외 사유를 따로 저장했습니다.

보간 비교 사본은 사용하지 않았습니다. 주 입력은 움직임지수와 결측 여부, 마지막 관측 이후 경과 시간, 현재까지 관측 이력 유무의 네 열입니다. 실제 값과 결측은 유지했으며 무한대처럼 숫자로 사용할 수 없는 값만 입력 사본에서 결측으로 표시합니다. 시간 공백은 연속 구간을 나누고, 과거 이력은 같은 환자·분할 안에서만 계산합니다. 통계적으로 튀는 값은 train에서 계산한 IQR 경계로 표시하지만 절삭하지 않습니다. 구간별 통계 특징·scaling·결측 대체·모델 학습은 수행하지 않았습니다.

## 결과를 읽을 때 주의할 점

학습용 관측표를 나눈 것이며 모델 학습·성능 평가까지 완료한 것은 아닙니다. 실제 위험 사건의 정답을 붙이지 않았습니다. 같은 환자가 여러 분할에 나타날 수 있고 반대로 일부 분할은 다른 환자들로 구성될 수 있습니다. 신규 환자 평가나 환자별 미래 예측 성능을 보장하지 않으므로 patient_overlap.csv와 시간 범위를 확인해야 합니다. 누락 수치도 그대로 남아 있어 알고리즘에 넣기 전에 train 기준 처리 방법이 필요합니다.

learning/private/의 표와 분할 인덱스는 식별자·상세 기록이 있어 GitHub에 올리지 않습니다. 공유 가능한 결과는 summary/의 집계표와 상태, figures/의 행 수 그래프입니다. 이번 추가 단계는 로컬에서 검증했으며 새 노트북의 Colab 전체 실행은 아직 확인하지 않았습니다.
'''
    (out/'learning/docs/time_split_report.md').write_text(text,encoding='utf-8')
    return data, config


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,default=Path('results_private'))
    parser.add_argument('--train-fraction',type=float,default=.6)
    parser.add_argument('--validation-fraction',type=float,default=.2)
    parser.add_argument('--embargo-seconds',type=int,default=180)
    args=parser.parse_args()
    rows,config=prepare_learning(args.data_dir,args.output_dir,args.train_fraction,args.validation_fraction,args.embargo_seconds)
    print(rows.to_string(index=False))
