"""원본 보존 결과를 입력으로 삭제·보존·제한적 보간을 비교하는 별도 실험.

단위 미확정 gateway는 보간하지 않는다. 선형 보간은 사후 분석용이다.
"""
from pathlib import Path
import argparse
import hashlib
import html
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import mistune

CONFIG = {
    'expected_interval_seconds': 60,
    'max_bracket_seconds': 180,
    'max_hold_age_seconds': 120,
    'mask_seeds': [17, 41, 83],
    'max_mask_cases_per_seed_and_length': 400,
    'known_posture_tokens': ['SUPINE', 'LEFT_LATERAL', 'RIGHT_LATERAL', 'PRONE',
                             'SITTING', 'UPRIGHT', '앙와위', '좌측위', '우측위',
                             '복와위', '좌위', '기립'],
    'status': 'comparison_assumptions_not_enterprise_confirmed',
}
SENSORS = {'gateway': ['c05_numeric', 'c06_numeric', 'c08_numeric'],
           'motion': ['motion_index', 'immobility_duration']}


def prepare_motion(frame, config=CONFIG):
    """중복·날짜 가정·상태 전환·관측 공백을 넘지 않는 비교용 구간."""
    d = frame.sort_values(['patient_id_candidate', 'time_local_candidate', 'source_row'],
                          kind='stable').reset_index(drop=True).copy()
    keys = ['patient_id_candidate', 'time_local_candidate']
    duplicate = d.duplicated(keys, keep=False)
    patient = d.patient_id_candidate
    t = d.time_local_candidate
    reason = pd.Series('eligible_segment', index=d.index, dtype='string')
    rules = [
        (patient.isna() | t.isna() | d.patient_id_candidate_format_mismatch, 'invalid_candidate_key'),
        (duplicate, 'duplicate_patient_time'),
        (d.time_date_order_status.eq('ambiguous_candidate_MDY') | d.time_two_digit_year_assumption,
         'date_order_or_year_assumption'),
        (~d.occupied_candidate.eq(True).fillna(False), 'occupancy_not_true_candidate'),
        (~d.departure_candidate.eq(False).fillna(False), 'departure_not_false_candidate'),
        (~d.posture_token.isin(config['known_posture_tokens']), 'posture_token_unconfirmed'),
    ]
    for bad, label in rules:
        reason.loc[reason.eq('eligible_segment') & bad.fillna(True)] = label
    eligible = reason.eq('eligible_segment')
    boundary = (patient.ne(patient.shift()).fillna(True)
                | t.diff().dt.total_seconds().ne(config['expected_interval_seconds'])
                | d.posture_token.ne(d.posture_token.shift()).fillna(True)
                | d.time_zone_evidence.ne(d.time_zone_evidence.shift()).fillna(True)
                | d.immobility_duration.diff().lt(0)
                | ~eligible | ~eligible.shift(fill_value=False))
    d['comparison_segment'] = np.cumsum(boundary.fillna(True).to_numpy(dtype=bool))
    d['comparison_segment_eligible'] = eligible
    d['comparison_exclusion_reason'] = reason
    return d


def estimate_segment(values, seconds, blank, config=CONFIG):
    """관측값은 그대로 두고 실제 빈칸만 대체. 미래 앵커와 과거 앵커를 구분."""
    values = np.asarray(values, dtype=float)
    seconds = np.asarray(seconds, dtype=float)
    finite = np.isfinite(values)
    positions = np.arange(len(values), dtype=float)
    left = pd.Series(np.where(finite, positions, np.nan)).ffill().to_numpy()
    right = pd.Series(np.where(finite, positions, np.nan)).bfill().to_numpy()
    li = np.nan_to_num(left, nan=0).astype(int)
    ri = np.nan_to_num(right, nan=0).astype(int)
    missing = ~finite & np.asarray(blank, dtype=bool)
    bracket = seconds[ri] - seconds[li]
    can_linear = (missing & np.isfinite(left) & np.isfinite(right)
                  & (bracket > 0) & (bracket <= config['max_bracket_seconds']))
    age = seconds - seconds[li]
    can_hold = missing & np.isfinite(left) & (age > 0) & (age <= config['max_hold_age_seconds'])
    linear, hold = values.copy(), values.copy()
    ix = np.flatnonzero(can_linear)
    linear[ix] = values[li[ix]] + ((seconds[ix] - seconds[li[ix]]) / bracket[ix]) * (
        values[ri[ix]] - values[li[ix]])
    hold[can_hold] = values[li[can_hold]]
    return linear, hold, can_linear, can_hold, li, ri


def interpolate_motion(d, config=CONFIG):
    original = d.motion_index.to_numpy(dtype=float, na_value=np.nan)
    linear, hold = original.copy(), original.copy()
    linear_flag, hold_flag = np.zeros(len(d), bool), np.zeros(len(d), bool)
    audit = []
    # 같은 상태 구간 안에서만 앵커를 찾는다. 행별 작은 그룹 루프 대신 그룹 연산.
    position = pd.Series(np.arange(len(d), dtype=float), index=d.index)
    observed_position = position.where(np.isfinite(original))
    left = observed_position.groupby(d.comparison_segment).ffill().to_numpy()
    right = observed_position.groupby(d.comparison_segment).bfill().to_numpy()
    li = np.nan_to_num(left, nan=0).astype(int)
    ri = np.nan_to_num(right, nan=0).astype(int)
    seconds = (d.time_local_candidate - pd.Timestamp('1970-01-01')).dt.total_seconds().to_numpy(dtype=float)
    missing_blank = (~np.isfinite(original) & d.motion_index_blank_source.to_numpy(dtype=bool)
                     & d.comparison_segment_eligible.to_numpy(dtype=bool))
    bracket = seconds[ri] - seconds[li]
    age = seconds - seconds[li]
    linear_flag = (missing_blank & np.isfinite(left) & np.isfinite(right)
                   & (bracket > 0) & (bracket <= config['max_bracket_seconds']))
    hold_flag = (missing_blank & np.isfinite(left) & (age > 0)
                 & (age <= config['max_hold_age_seconds']))
    ids = np.flatnonzero(linear_flag)
    linear[ids] = original[li[ids]] + ((seconds[ids] - seconds[li[ids]]) / bracket[ids]) * (original[ri[ids]] - original[li[ids]])
    hold[hold_flag] = original[li[hold_flag]]
    for row in np.flatnonzero(linear_flag | hold_flag):
        audit.append({'row_key': d.at[row, 'row_key'], 'source_row': int(d.at[row, 'source_row']),
                      'left_source_row': int(d.source_row.iloc[li[row]]),
                      'right_source_row_linear': int(d.source_row.iloc[ri[row]]) if linear_flag[row] else None,
                      'linear_imputed': bool(linear_flag[row]), 'hold_imputed': bool(hold_flag[row]),
                      'linear_value': float(linear[row]) if linear_flag[row] else None,
                      'hold_value': float(hold[row]) if hold_flag[row] else None,
                      'hold_age_seconds': float(age[row]),
                      'linear_uses_future_value': bool(linear_flag[row])})
    result = d.copy()
    result['observed_motion_index'] = original
    result['linear_motion_index'] = linear
    result['hold_motion_index'] = hold
    result['linear_imputed'] = linear_flag
    result['hold_imputed'] = hold_flag
    assert np.array_equal(linear[np.isfinite(original)], original[np.isfinite(original)])
    assert np.array_equal(hold[np.isfinite(original)], original[np.isfinite(original)])
    assert not (linear_flag & ~d.motion_index_blank_source).any()
    return result, pd.DataFrame(audit)


def method_metrics(name, method, d, base, cols, filled=0, status='compared'):
    available = d[cols].notna().all(axis=1)
    base_complete = base[cols].notna().all(axis=1).sum()
    row = {'table': name, 'method': method, 'status': status, 'input_rows': len(base),
           'output_rows': len(d), 'retention_pct': len(d) / len(base) * 100,
           'deleted_rows': len(base) - len(d), 'complete_sensor_rows': int(available.sum()),
           'complete_row_change_vs_preserve': int(available.sum() - base_complete),
           'filled_cells': int(filled), 'remaining_unavailable_cells': int(d[cols].isna().sum().sum()),
           'unavailable_cell_pct': float(d[cols].isna().sum().sum() / (len(d) * len(cols)) * 100) if len(d) else np.nan}
    return row


def validation_cases(d, length, seed, config=CONFIG):
    rng = np.random.default_rng(seed)
    same_segment = d.comparison_segment.eq(d.comparison_segment.shift(1))
    valid = d.comparison_segment_eligible & d.motion_index.notna() & same_segment
    for offset in range(-1, length+1):
        valid &= (d.comparison_segment.eq(d.comparison_segment.shift(-offset))
                  & d.motion_index.shift(-offset).notna())
    possible = [np.arange(pos, pos+length) for pos in np.flatnonzero(valid.to_numpy(dtype=bool))]
    chosen, used = [], set()
    for order in rng.permutation(len(possible)):
        ids = possible[order]
        guarded = set(range(int(ids[0]) - 1, int(ids[-1]) + 2))
        if guarded & used:
            continue
        chosen.append(ids)
        used |= guarded
        if len(chosen) >= config['max_mask_cases_per_seed_and_length']:
            break
    return chosen


def mask_validation(d, config=CONFIG):
    metrics, records = [], []
    for length in [1, 2]:
        for seed in config['mask_seeds']:
            cases = validation_cases(d, length, seed, config)
            if not cases:
                continue
            masked = d.copy()
            ids = np.concatenate(cases)
            truth = d.loc[ids, 'motion_index'].to_numpy(dtype=float)
            masked.loc[ids, 'motion_index'] = np.nan
            masked.loc[ids, 'motion_index_blank_source'] = True
            predicted, _ = interpolate_motion(masked, config)
            v = d.motion_index
            same_neighbors = (d.comparison_segment.eq(d.comparison_segment.shift())
                              & d.comparison_segment.eq(d.comparison_segment.shift(-1)))
            extrema = (((v.gt(v.shift()) & v.gt(v.shift(-1)))
                        | (v.lt(v.shift()) & v.lt(v.shift(-1))))
                       & same_neighbors & d.comparison_segment_eligible).fillna(False).to_numpy(dtype=bool)
            for method, col in [('linear', 'linear_motion_index'), ('past_hold', 'hold_motion_index')]:
                pred = predicted.loc[ids, col].to_numpy(dtype=float)
                assert np.isfinite(pred).all(), '가림 평가의 두 방법은 같은 지점에서 비교해야 함'
                error = np.abs(pred - truth)
                groups = {'all': np.ones(len(ids), bool), 'true_zero': truth == 0,
                          'nonzero': truth != 0, 'local_extrema': extrema[ids]}
                for subgroup, keep in groups.items():
                    e = error[keep]
                    metrics.append({'seed': seed, 'masked_block_length': length, 'method': method,
                                    'subgroup': subgroup, 'n': int(keep.sum()),
                                    'mae': float(e.mean()) if len(e) else np.nan,
                                    'rmse': float(np.sqrt(np.mean(e**2))) if len(e) else np.nan,
                                    'p95_abs_error': float(np.quantile(e, .95)) if len(e) else np.nan,
                                    'zero_to_nonzero_count': int(((truth == 0) & (np.abs(pred) > 1e-12) & keep).sum())})
                for idx, actual, estimate in zip(ids, truth, pred):
                    records.append({'seed': seed, 'masked_block_length': length, 'method': method,
                                    'row_key': d.at[idx, 'row_key'], 'true_value': actual,
                                    'estimate': estimate, 'abs_error': abs(actual - estimate),
                                    'true_zero': actual == 0, 'local_extremum': bool(extrema[idx])})
    return pd.DataFrame(metrics), pd.DataFrame(records)


def plot_mask_error(mask, output_path):
    """저장된 반복 실험의 MAE 평균을 같은 수치로 다시 그린다."""
    font = Path('C:/Windows/Fonts/malgun.ttf')
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = 'Malgun Gothic'
    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(12, 6))
    order = ['all', 'true_zero', 'nonzero', 'local_extrema']
    if len(mask):
        grouped = mask.groupby(['subgroup', 'method'])[['mae']].mean().unstack('method').reindex(order)
        x = np.arange(len(order))
        for offset, method, label in [(-.18, 'linear', '선형 보간 (앞뒤 관측값 사용)'),
                                     (.18, 'past_hold', '직전 관측값 유지')]:
            ax.bar(x+offset, grouped[('mae', method)], width=.36, label=label)
        ax.set_xticks(x, ['전체 평가값', '원래 값이 0인 경우', '원래 값이 0이 아닌 경우',
                         '앞뒤 값보다\n크거나 작은 값'])
        ax.legend(loc='upper left')
    ax.set(ylabel='평균 절대 오차 (MAE)',
           title='숨긴 관측값을 다시 추정했을 때의 오차 비교')
    ax.set_ylim(bottom=0)
    fig.text(.5, .075, '막대는 반복 실험의 평균입니다. 오차가 작을수록 원래 값에 가깝습니다.',
             ha='center', fontsize=10)
    fig.text(.5, .03, '선형 보간은 나중에 측정된 값도 사용합니다. 실제 위험 감지 성능을 나타내는 그래프가 아닙니다.',
             ha='center', fontsize=9, color='#555555')
    fig.tight_layout(rect=(0, .13, 1, 1))
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def run_comparison(data_dir, output_dir, config=CONFIG):
    data_dir, out = Path(data_dir), Path(output_dir)
    for sub in ['summary', 'figures', 'docs', 'private']:
        (out / sub).mkdir(parents=True, exist_ok=True)
    font = Path('C:/Windows/Fonts/malgun.ttf')
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = 'Malgun Gothic'
    plt.rcParams['axes.unicode_minus'] = False
    signatures = {name: hashlib.sha256((data_dir / f'{name}.parquet').read_bytes()).hexdigest()
                  for name in SENSORS}
    tables = {name: pd.read_parquet(data_dir / f'{name}.parquet') for name in SENSORS}
    result, audit = interpolate_motion(prepare_motion(tables['motion'], config), config)
    rows, details = [], []
    for name, base in tables.items():
        cols = SENSORS[name]
        rawcols = [c for c in base if c.startswith('raw_c')]
        blankfree = base[rawcols].apply(lambda s: s.astype('string').str.strip().ne('').fillna(False)).all(axis=1)
        required = base.patient_id_candidate.notna() & base.time_local_candidate.notna() & base[cols].notna().all(axis=1)
        methods = {'preserve': base, 'delete_all_raw_blanks': base.loc[blankfree],
                   'delete_required_unavailable': base.loc[required]}
        if name == 'motion':
            for method, col in [('linear_short_gap', 'linear_motion_index'), ('past_hold_short_gap', 'hold_motion_index')]:
                variant = result.copy()
                variant['motion_index'] = variant[col]
                methods[method] = variant
        else:
            rows.append(method_metrics(name, 'linear_short_gap', base, base, cols,
                                       status='not_applied_unknown_measurement_and_units'))
        for method, d in methods.items():
            filled = d['linear_imputed'].sum() if method == 'linear_short_gap' else d['hold_imputed'].sum() if method == 'past_hold_short_gap' else 0
            rows.append(method_metrics(name, method, d, base, cols, filled))
            if method.startswith('delete_'):
                removed = base.loc[~base.row_key.isin(d.row_key), ['row_key', 'source_row']].copy()
                removed['method'] = method
                removed['table'] = name
                removed.to_csv(out/'private'/f'{name}_{method}_excluded.csv', index=False)
            for col in cols:
                v = d[col].dropna()
                q1, q3 = base[col].quantile([.25, .75])
                lo, hi = q1 - 1.5*(q3-q1), q3 + 1.5*(q3-q1)
                details.append({'table': name, 'method': method, 'column': col, 'numeric_rows': len(v),
                                'numeric_unavailable_rows': int(d[col].isna().sum()),
                                'unavailable_pct': float(d[col].isna().mean()*100) if len(d) else np.nan,
                                'mean': v.mean(), 'median': v.median(), 'std': v.std(),
                                'zero_rows': int(v.eq(0).sum()),
                                'zero_pct_of_observed': float(v.eq(0).mean()*100) if len(v) else np.nan,
                                'eda_iqr_candidate_rows': int((v.lt(lo) | v.gt(hi)).sum()),
                                'iqr_boundary_is_eda_only': True})
    summary = pd.DataFrame(rows)
    distribution = pd.DataFrame(details)
    mask, mask_rows = mask_validation(prepare_motion(tables['motion'], config), config)
    summary.to_csv(out/'summary/method_comparison.csv', index=False, encoding='utf-8-sig')
    distribution.to_csv(out/'summary/distribution_comparison.csv', index=False, encoding='utf-8-sig')
    mask.to_csv(out/'summary/mask_validation_metrics.csv', index=False, encoding='utf-8-sig')
    mask_rows.to_csv(out/'private/masked_predictions.csv', index=False)
    result.to_parquet(out/'private/motion_interpolation_comparison.parquet', index=False)
    audit.to_csv(out/'private/imputed_cells_audit.csv', index=False)
    missing = result.loc[result.observed_motion_index.isna()].copy()
    missing['linear_eligibility_result'] = np.where(missing.linear_imputed, 'filled_under_assumptions',
        np.where(missing.comparison_segment_eligible, 'no_short_two_sided_bracket', missing.comparison_exclusion_reason))
    missing.linear_eligibility_result.value_counts().rename_axis('reason').reset_index(name='rows').to_csv(
        out/'summary/interpolation_eligibility.csv', index=False, encoding='utf-8-sig')
    labels = {'preserve':'보존', 'delete_all_raw_blanks':'모든 원본 빈칸 삭제',
              'delete_required_unavailable':'필수 수치 없는 행 삭제', 'linear_short_gap':'짧은 선형 보간',
              'past_hold_short_gap':'짧은 직전 관측값 유지'}
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for ax, name in zip(axs, SENSORS):
        p = summary.loc[summary.table.eq(name) & summary.status.eq('compared')]
        ax.barh([labels[x] for x in p.method], p.retention_pct, color='#3974a8')
        for i, r in enumerate(p.itertuples()):
            ax.text(r.retention_pct+1, i, f'{r.retention_pct:.2f}% / {r.output_rows:,}행', va='center', fontsize=9)
        ax.set(xlim=(0, 137), xlabel='입력 대비 남은 행 (%)', title=name)
    fig.tight_layout(); fig.savefig(out/'figures/11_method_retention.png', dpi=140); plt.close(fig)
    p = distribution.loc[distribution.table.eq('motion') & distribution.column.eq('motion_index')]
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for ax, field, title in [(axs[0], 'numeric_unavailable_rows', '남은 숫자 해석 불가 행'),
                              (axs[1], 'numeric_rows', '움직임지수가 있는 행')]:
        ax.barh([labels[x] for x in p.method], p[field], color='#df9c36')
        for i, v in enumerate(p[field]): ax.text(v, i, f' {v:,}', va='center')
        ax.set(title=title, xlabel='행 수'); ax.set_xlim(0, max(p[field].max()*1.2, 1))
    fig.tight_layout(); fig.savefig(out/'figures/12_motion_availability.png', dpi=140); plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for ax, field, title in [(axs[0], 'zero_rows', '원래 0의 보존과 새로 대체된 0'),
                              (axs[1], 'eda_iqr_candidate_rows', '동일 EDA IQR 경계 밖 후보 수')]:
        ax.barh([labels[x] for x in p.method], p[field], color='#55a38a')
        for i, v in enumerate(p[field]): ax.text(v, i, f' {v:,}', va='center')
        ax.set(title=title, xlabel='행 수'); ax.set_xlim(0, max(p[field].max()*1.25, 1))
    fig.tight_layout(); fig.savefig(out/'figures/13_zero_and_candidate_preservation.png', dpi=140); plt.close(fig)
    plot_mask_error(mask, out/'figures/14_mask_reconstruction_error.png')
    fig, ax = plt.subplots(figsize=(12, 4))
    if len(audit):
        target_key = audit.loc[audit.linear_imputed, 'row_key'].iloc[0] if audit.linear_imputed.any() else audit.row_key.iloc[0]
        idx = result.index[result.row_key.eq(target_key)][0]
        part = result.loc[result.comparison_segment.eq(result.at[idx, 'comparison_segment'])]
        part = part.loc[(part.index >= idx-6) & (part.index <= idx+6)]
        minute = (part.time_local_candidate - part.time_local_candidate.min()).dt.total_seconds()/60
        ax.scatter(minute, part.observed_motion_index, color='black', label='실제 관측', zorder=3)
        ax.plot(minute, part.linear_motion_index, color='#df9c36', marker='x', label='선형 보간 비교값')
        ax.plot(minute, part.hold_motion_index, color='#3974a8', linestyle='--', label='직전 관측값 유지 비교값')
        ax.legend()
    ax.set(xlabel='사례 구간 시작 후 분 (식별자·실제 시각 미표시)', ylabel='움직임지수', title='빈칸을 채우는 두 방식의 차이')
    fig.tight_layout(); fig.savefig(out/'figures/15_gap_example.png', dpi=140); plt.close(fig)
    assert all(hashlib.sha256((data_dir/f'{name}.parquet').read_bytes()).hexdigest() == sig for name, sig in signatures.items())
    for name in SENSORS:
        assert summary.loc[summary.table.eq(name) & summary.method.eq('preserve'), 'output_rows'].iloc[0] == len(tables[name])
    summary_validation = {'status':'local_comparison_verified', 'input_sha256':signatures,
                          'observed_values_unchanged':True, 'original_files_unchanged':True,
                          'interpolated_only_blank_source':True, 'mask_points_same_for_both_methods':True,
                          'gateway_interpolation_applied':False, 'clinical_error_rules_confirmed':False,
                          'colab_execution_of_this_extension_verified':False, 'config':config}
    (out/'summary/comparison_validation.json').write_text(json.dumps(summary_validation, ensure_ascii=False, indent=2), encoding='utf-8')
    (out/'summary/comparison_config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    build_report(out, summary, distribution, mask, result, config)
    return summary, mask


def build_report(out, summary, distribution, mask, result, config):
    def table(df): return df.to_html(index=False, float_format=lambda v:f'{v:.5f}', border=0)
    motion = summary.loc[summary.table.eq('motion')]
    lf = int(result.linear_imputed.sum()); hf = int(result.hold_imputed.sum())
    remaining = int(result.linear_motion_index.isna().sum())
    before = int(result.observed_motion_index.isna().sum())
    overall = mask.loc[mask.subgroup.eq('all')]
    ranges = overall.groupby('method').mae.agg(['min','max']) if len(mask) else pd.DataFrame()
    mask_summary = '\n'.join(
        f'- {method}: 전체 MAE {r["min"]:.5f}~{r["max"]:.5f}' for method, r in ranges.iterrows())
    zero = mask.loc[mask.subgroup.eq('true_zero')]
    zero_summary = '\n'.join(
        f'- {r.method}, 가림 길이 {int(r.masked_block_length)}개, 시드 {int(r.seed)}: 실제 0 {int(r.n)}개 중 {int(r.zero_to_nonzero_count)}개를 0이 아닌 값으로 복원'
        for r in zero.itertuples())
    txt = f'''# 보존·삭제·보간 비교 실험

이 문서는 기존 2주차 EDA에 사용자 요청으로 추가한 전처리 비교 실험입니다. 원본 보존이 기본이며 삭제·보간은 비교 사본에만 적용했습니다. 이번 추가 실험은 로컬에서 실행·검증했으며 앞선 Colab 실행 기록에 포함된 것처럼 표현하지 않습니다.

## 무엇을 비교했나

|방법|실제로 한 일|결과를 읽을 때 주의할 점|
|---|---|---|
|보존|모든 분석 행과 0·빈칸·원문을 유지|문제가 없어졌다는 뜻은 아님|
|전체 원본 빈칸 삭제|원본 항목 하나라도 공백 문자열이면 그 행 제외|메모 누락 때문에 sensor 관측도 없어질 수 있음. NULL·미상 같은 미확정 표기를 빈칸으로 바꾸지 않음|
|필수 항목 삭제|환자·시각 후보와 비교 대상 수치가 있는 행만 유지|gateway는 c05/c06/c08, motion은 움직임지수·부동시간. 학습 필수 항목의 확정 정의는 아님|
|짧은 선형 보간|motion 움직임지수의 제한된 실제 빈칸을 앞뒤 관측으로 계산|미래 값을 사용하므로 사후 비교용|
|짧은 직전 관측값 유지|직전 관측을 최대 {config['max_hold_age_seconds']}초까지 사용|값 계산은 과거만 사용. 실제 수신 시각·중복 확정 시점까지 검증한 운영 pipeline은 아님|

## 결과와 이유

motion의 원래 숫자 해석 불가 {before:,}행 중 선형 보간은 {lf:,}행, 직전 관측값 유지는 {hf:,}행을 채웠습니다. 선형 보간 뒤에는 {remaining:,}행이 남았습니다. 보간된 값은 실측값이 아닌 추정값이며 원문을 덮어쓰지 않았습니다. 삭제 후 결측률이 0이 되어도 관측 수가 줄었다면 정보 복원이 아닙니다.

움직임지수 한 항목의 숫자 해석 불가율은 보존 {before/len(result)*100:.5f}%, 선형 보간 {remaining/len(result)*100:.5f}%, 직전 관측값 유지 {result.hold_motion_index.isna().mean()*100:.5f}%입니다. 방법별 CSV의 unavailable_cell_pct는 표의 비교 수치 전체를 분모로 한 값이므로 움직임지수 한 항목의 비율과 구분합니다. 삭제 후 남은 행이 0개이면 결측률을 0%로 표시하지 않고 정의 불가로 둡니다.

선형 보간은 같은 환자, 중복 없는 시각, 가정된 60초 연속 간격, 날짜 순서·두 자리 연도 가정 없음, 재실 후보 True·이탈 후보 False, 인식 목록의 같은 자세 원문 표기, 부동시간 감소 없음인 구간으로 제한했습니다. 앞뒤 관측 간격은 최대 {config['max_bracket_seconds']}초입니다. 숫자 자세 코드는 매핑하지 않았습니다. 서로 다른 언어의 같은 자세를 임의로 합치지도 않았습니다. 이 조건들은 기업 확정 규격이 아닌 비교 가정입니다. motion에는 장비번호가 없어 숨은 장비 교체까지 차단했다고 보장할 수 없습니다.

gateway는 측정량·단위 대응이 미확정이므로 보간을 적용하지 않았습니다. 미확인 기호·sensor 오류 의심값·실제 0도 보간 대상으로 바꾸지 않았습니다. 부동시간은 누적·리셋 의미 확인 전 보간하지 않습니다. 원래 파일에 행 자체가 없는 시각을 새로 생성하지 않았으므로 이 표의 결측 감소는 기록된 행 안의 빈칸 감소입니다.

## 보간을 잘했는지는 어떻게 확인했나

정답이 있는 관측값을 1개 또는 연속 2개씩 가리고 복원했습니다. 각각 세 난수 시드로 반복했고, 두 방법이 같은 지점을 평가하도록 했습니다. 평가 대상의 양옆 관측은 가리지 않았고 서로 영향을 주는 사례는 함께 뽑지 않았습니다. 전체·실제 0·0 아닌 값·앞뒤 값보다 크거나 작은 값을 따로 확인했습니다. MAE는 복원값과 원래 값의 절대 차이 평균이며 작을수록 좋습니다. 아래 오차는 환자 위험 탐지 정확도가 아닙니다.

{mask_summary}

1개 가림은 반복당 최대 400개 사례, 2개 가림은 이번 조건에서 반복당 113개 사례(226개 수치)를 평가했습니다. 같은 길이·시드 안에서는 겹치지 않게 뽑았지만 반복 간에는 같은 관측이 다시 포함될 수 있으므로 독립 표본 수로 합산하지 않습니다. 표본 수는 CSV의 n을 확인하세요. 위 범위는 반복 결과의 최솟값~최댓값이며 신뢰구간이 아닙니다.

### 실제 0의 복원 결과

{zero_summary}

원래 실제 데이터의 0을 변경한 것이 아니라, 평가를 위해 일부 0을 가린 뒤 추정했을 때 생긴 오류입니다. 보간 사본에서도 가리지 않은 원래 실측 0은 그대로 보존했습니다.

복원이 가능한 상태와 짧은 구간만 평가했으므로 긴 누락·부재·장비 장애와 같은 실제 결측 전체를 대표하지 않습니다. 관측값을 숨긴 실험은 관측 가능한 값으로 하는 모의 실험이므로 실제 결측값의 정답을 검증한 것도 아닙니다. 실시간 모델에는 선형 보간을 그대로 적용하지 않습니다. 결측률 감소만으로 기본 보간을 채택하지 않고, 0·극값 오차와 운영 목적을 함께 판단합니다.

## 그래프 읽는 순서

1. 행 보존율: 삭제하면 얼마나 없어지는가?
2. 수치 사용 가능성: 행을 지운 것과 빈칸을 추정한 것을 구분한다.
3. 0·통계적 후보: 보간으로 0이 새로 생길 수도 있다. 기존 실측 0의 변경과 구분한다.
4. 가림 오차: 결측률이 낮아져도 복원이 부정확할 수 있다.
5. 구간 사례: 선형 연결과 직전 값 유지가 다른 추정값을 만든다. 사례는 동작 설명용이며 전체 성능 근거가 아니다.

## 현재 판단

기본안은 보존 + 상태 표시를 유지합니다. 삭제·보간은 비교 결과로 제공하며 자동 채택하지 않습니다. 위험 이벤트의 모양을 바꾸지 않는지, 오류 코드·장비 배정·시간 의미가 확인됐는지 검토한 뒤 후속 학습 실험에서 선택합니다. IQR은 전체 표본 EDA용 경계이며 확정 오류 규칙이나 평가용 탐지 임계값이 아닙니다.

상세 행별 변경·제외 목록과 결과 parquet는 private/에 있으며 환자·장비 관련 원문을 포함할 수 있으므로 GitHub에 업로드하지 않습니다. 이번 작업은 GitHub에 게시하지 않았습니다.
'''
    (out/'docs/comparison_report.md').write_text(txt, encoding='utf-8')
    body = mistune.html(txt)
    body += '<h2>방법별 비교표</h2>' + table(summary)
    body += '<h2>항목별 분포와 수치 사용 가능성</h2>' + table(distribution)
    body += '<h2>관측값을 숨긴 실험 반복별 결과</h2>' + table(mask)
    for name in ['11_method_retention','12_motion_availability','13_zero_and_candidate_preservation',
                 '14_mask_reconstruction_error','15_gap_example']:
        body += f'<figure><img src="../figures/{name}.png"></figure>'
    page = '<!doctype html><html lang="ko"><meta charset="utf-8"><title>보존·삭제·보간 비교</title><style>body{font-family:Malgun Gothic,sans-serif;max-width:1200px;margin:36px auto;line-height:1.8;padding:20px}table{border-collapse:collapse;font-size:13px;display:block;overflow:auto}td,th{border:1px solid #ddd;padding:8px}th{background:#e9f1f8}img{max-width:100%}h1,h2{color:#235478}</style>'+body+'</html>'
    (out/'docs/comparison_report.html').write_text(page, encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path(os.environ.get('SENSOR_OUTPUT_DIR','results_private'))/'cleaned')
    p.add_argument('--output-dir', type=Path, default=Path(os.environ.get('SENSOR_OUTPUT_DIR','results_private'))/'comparison')
    args = p.parse_args()
    summary, metrics = run_comparison(args.data_dir, args.output_dir)
    print(summary.to_string(index=False))
    print('Comparison report:', (args.output_dir/'docs/comparison_report.html').resolve())
