"""보간 복원 실험과 중복/결측 구조 검토. 임상 정확도 평가가 아니다."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from preprocess import (interpolate_motion, outlier_flags, KEYS, NUM, save_csv)


def duplicate_review(clean):
    records = []
    for name in ['gateway', 'motion']:
        d = clean[name]
        serial = 'c01' if name == 'gateway' else 'NO'
        payload = [c for c in d if not c.startswith('_') and c != serial]
        duplicate = d.duplicated(KEYS[name], keep=False)
        for key, group in d.loc[duplicate].groupby(KEYS[name], dropna=False, sort=False):
            conflicts = [c for c in payload if group[c].nunique(dropna=False) > 1]
            records.append({'table': name, 'source_row_ids': '|'.join(group._row_id),
                            'rows': len(group), 'distinct_payloads': len(group[payload].drop_duplicates()),
                            'kind': 'conflicting_payload' if conflicts else 'identical_payload',
                            'conflict_columns': '|'.join(conflicts)})
    detail = pd.DataFrame(records)
    summary = detail.groupby(['table', 'kind']).agg(groups=('rows', 'size'), rows=('rows', 'sum')).reset_index()
    return detail, summary


def missing_runs(m):
    records = []
    for _, g in m.groupby('환자번호', sort=False):
        g = g.sort_values(['측정일시', '_source_row'])
        missing = g['움직임지수'].isna()
        # 연속 결측이어도 시각 중복/미확인/120초 초과이면 별도 구간.
        gap = g['측정일시'].diff().dt.total_seconds()
        boundaries = missing.ne(missing.shift()) | gap.isna() | gap.le(0) | gap.gt(120)
        for _, block in g.loc[missing].groupby(boundaries.cumsum()[missing], sort=False):
            records.append({'rows': len(block), 'first_row_id': block._row_id.iloc[0],
                            'span_seconds': (block['측정일시'].iloc[-1]-block['측정일시'].iloc[0]).total_seconds()})
    detail = pd.DataFrame(records)
    summary = detail.groupby('rows').agg(blocks=('rows','size'), missing_rows=('rows','sum')).reset_index()
    return detail, summary


def mask_observations(m, seed, fraction=.1):
    """값 크기를 보지 않고 관측 행을 추출. 가린 행끼리 인접하지 않는다."""
    rng = np.random.default_rng(seed)
    chosen = []
    for _, g in m.groupby('환자번호', sort=False):
        g = g.sort_values(['측정일시', '_source_row'])
        positions = np.flatnonzero(g['움직임지수'].notna().to_numpy() & g['측정일시'].notna().to_numpy())
        rng.shuffle(positions)
        blocked = set()
        limit = max(1, int(len(positions)*fraction))
        selected = []
        for p in positions:
            if p in blocked: continue
            selected.append(g.index[p]); blocked.update([p-1, p, p+1])
            if len(selected) >= limit: break
        chosen.extend(selected)
    return pd.Index(chosen)


def imputation_validation(clean, config, seeds=(20261026, 20261027, 20261028)):
    """추출한 관측값을 NA로 가리고 기준도 다시 적합. 실제 결측의 정답은 모른다.
    동일한 수용 지점에서 선형 보간과 직전 관측 유지의 오차를 비교한다.
    직전 관측 유지도 비교 지점 선택은 미래 문맥을 쓰므로 온라인 검증은 아니다.
    """
    m = clean['motion']; records = []; coverage = []
    for seed in seeds:
        ids = mask_observations(m, seed)
        hidden = m.copy(); hidden.loc[ids, '움직임지수'] = pd.NA
        # 실제 가린 값이 IQR 기준 계산에 들어가지 않도록 재계산한다.
        flags, _ = outlier_flags({'gateway': clean['gateway'].iloc[:0], 'motion': hidden}, config)
        recovered, changes = interpolate_motion(hidden, flags['motion'], config['interpolation_max_span_seconds'])
        accepted = ids[recovered.loc[ids, '움직임지수'].notna().to_numpy()]
        coverage.append({'seed': seed, 'masked_observations': len(ids), 'recovered_observations': len(accepted),
                         'recovery_coverage': len(accepted)/len(ids)})
        left = pd.Series(np.nan, index=m.index); right = left.copy()
        for _, g in hidden.groupby('환자번호', sort=False):
            g = g.sort_values(['측정일시', '_source_row'])
            left.loc[g.index] = g['움직임지수'].shift(1).astype(float)
            right.loc[g.index] = g['움직임지수'].shift(-1).astype(float)
        for i in accepted:
            truth = float(m.at[i, '움직임지수']); a = left.at[i]; b = right.at[i]
            for method, prediction in [('linear_offline', float(recovered.at[i, '움직임지수'])), ('previous_value', a)]:
                records.append({'seed': seed, 'row_id': m.at[i, '_row_id'], 'method': method,
                                'truth': truth, 'prediction': prediction, 'absolute_error': abs(prediction-truth),
                                'squared_error': (prediction-truth)**2,
                                'true_zero': truth == 0,
                                'local_extremum': truth < min(a,b) or truth > max(a,b)})
    detail = pd.DataFrame(records)
    metrics = []
    if len(detail):
        for (seed, method), g in detail.groupby(['seed','method']):
            for stratum, rows in [('all', g), ('true_zero', g[g.true_zero]), ('local_extremum', g[g.local_extremum])]:
                metrics.append({'seed': seed, 'method': method, 'stratum': stratum, 'n': len(rows),
                                'MAE': rows.absolute_error.mean(), 'RMSE': np.sqrt(rows.squared_error.mean()),
                                'p95_absolute_error': rows.absolute_error.quantile(.95),
                                'zero_changed_to_positive': int((rows.true_zero & rows.prediction.gt(0)).sum())})
    return detail, pd.DataFrame(metrics), pd.DataFrame(coverage)


def verify_invariants(result):
    checks = []
    raw, clean = result['raw'], result['clean']
    def record(name, ok, detail):
        checks.append({'check': name, 'passed': bool(ok), 'detail': str(detail)})
    for name in clean:
        record(name+'_rows_preserved', len(raw[name])==len(clean[name]) and raw[name]._row_id.equals(clean[name]._row_id),len(clean[name]))
    motion = clean['motion']; filled = result['variants'][('motion','offline_short_gap')]
    observed = motion['움직임지수'].notna()
    record('observed_motion_values_unchanged', motion.loc[observed,'움직임지수'].equals(filled.loc[observed,'움직임지수']), int(observed.sum()))
    changed = result['audit'].query("stage == 'interpolate'")
    filled_ids = set(filled.loc[motion['움직임지수'].isna() & filled['움직임지수'].notna(),'_row_id'])
    record('each_imputation_audited', filled_ids==set(changed.row_id) and len(filled_ids)==len(changed),len(filled_ids))
    selected = filled[filled._row_id.isin(filled_ids)]
    record('imputed_context_present_no_exit', (selected['재실'].eq('1') & selected['이탈'].eq('0')).all(),len(selected))
    joined = result['joined']; matched = joined.motion_row_id.notna()
    record('join_no_row_multiplication', len(joined)<=len(clean['gateway']),len(joined))
    record('motion_join_no_future', joined.loc[matched,'motion_age_seconds'].ge(0).all(),int(matched.sum()))
    record('motion_join_tolerance', joined.loc[matched,'motion_age_seconds'].le(result['config']['join_tolerance_seconds']).all(),'seconds')
    record('ambiguous_motion_key_blocked', joined.loc[joined.motion_key_ambiguous.eq(True),'motion_row_id'].isna().all(),'latest duplicate key')
    record('all_gateway_numeric_preserved_in_default', all(result['variants'][('gateway','preserve_flags')][c].equals(clean['gateway'][c]) for c in NUM['gateway']), 'c05,c06,c08')
    result_df=pd.DataFrame(checks)
    if not result_df.passed.all(): raise AssertionError(result_df.loc[~result_df.passed].to_string(index=False))
    return result_df


def run_review(result):
    root = Path(result['output_dir']); clean = result['clean']
    duplicate_detail, duplicates = duplicate_review(clean)
    missing_detail, gaps = missing_runs(clean['motion'])
    detail, metrics, coverage = imputation_validation(clean, result['config'])
    checks = verify_invariants(result)
    old, old_audit = interpolate_motion(clean['motion'], result['outliers']['motion'], result['config']['interpolation_max_span_seconds'], strict_context=False)
    current = result['variants'][('motion','offline_short_gap')]
    blocked = old['움직임지수'].notna() & current['움직임지수'].isna()
    m = clean['motion']
    reasons = pd.DataFrame({'row_id':m.loc[blocked,'_row_id'], 'occupancy':m.loc[blocked,'재실'],
                            'exit':m.loc[blocked,'이탈'], 'posture':m.loc[blocked,'자세']})
    context = reasons.groupby(['occupancy','exit','posture'],dropna=False).size().reset_index(name='blocked_fills')
    revisions = pd.DataFrame([{'method':'v1_same_state','filled_rows':len(old_audit)},
                              {'method':'v2_present_no_exit_known_posture','filled_rows':int((m['움직임지수'].isna() & current['움직임지수'].notna()).sum())},
                              {'method':'preserve_flags_recommended','filled_rows':0}])
    outputs={'duplicate_groups':duplicates,'missing_run_lengths':gaps,'mask_validation_metrics':metrics,
             'mask_validation_coverage':coverage,'invariant_checks':checks,'imputation_revision':revisions,
             'blocked_imputation_context':context}
    for name, d in outputs.items(): save_csv(d,root/'summary'/f'{name}.csv')
    for name,d in {'duplicate_groups':duplicate_detail,'missing_blocks':missing_detail,'masked_validation_predictions':detail,'v1_imputations_blocked':reasons}.items():
        save_csv(d,root/'audit'/f'{name}.csv.gz')
    result['summary'].update(outputs)
    return outputs
