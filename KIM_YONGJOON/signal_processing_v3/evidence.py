"""Length, real-signal distortion, startup status and label-readiness evidence.

All distortion metrics compare with observations, not a known clean signal.
Only training retention selects the suggested input length; no prediction scores.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from filters import CAUSAL, finite_runs, max_missing_run


def startup_status(values, boundary):
    x = np.asarray(values, float)
    support = np.zeros(len(x), dtype=int)
    for a, b in finite_runs(x, boundary):
        support[a:b] = np.arange(1, b-a+1)
    status = np.select([support == 0, support < 3],
                       ['ineligible_or_missing', 'warmup_under_3'], default='ready_3_or_more')
    return support, status


def length_comparison(m, cfg, lengths=(5, 15, 30, 60)):
    rows = []
    for length in lengths:
        minimum = int(np.ceil(length * cfg.get('comparison_min_real_fraction', .5)))
        for split, subset in m.loc[m.split.ne('purged')].groupby('split', sort=True):
            candidate = kept = observed = real = padded = 0
            patients = set(); values = []
            for _, g in subset.groupby('stream_id', sort=True):
                for _, segment in g.groupby(g.time.diff().dt.total_seconds().ne(cfg['grid_seconds']).cumsum()):
                    for i in range(0, len(segment), length):
                        p = segment.iloc[i:i+length]; x = p['움직임지수'].to_numpy(float)
                        candidate += 1
                        if (len(x) < minimum or np.isfinite(x).mean() < cfg['minimum_observed_fraction']
                            or max_missing_run(x) > cfg['maximum_missing_run']
                            or (cfg.get('reject_conflicted_windows', False) and p.conflict.any())):
                            continue
                        kept += 1; real += len(x); observed += int(np.isfinite(x).sum())
                        padded += int(len(x) < length); patients.add(p.patient.iloc[0])
                        values.append(x[np.isfinite(x)])
            denominator = int(subset['움직임지수'].notna().sum())
            v = np.concatenate(values) if values else np.array([])
            rows.append({'length_samples': length, 'stride_samples': length, 'minimum_real_samples': minimum,
                'split': split, 'candidate_windows': candidate, 'accepted_windows': kept,
                'retained_real_steps': real, 'retained_observations': observed,
                'available_observations': denominator, 'observation_retention': observed/max(1, denominator),
                'observed_fraction_in_accepted': observed/max(1, real), 'retained_patients': len(patients),
                'available_patients': subset.patient.nunique(), 'padded_windows': padded,
                'padding_steps': kept*length-real, 'retained_zeros': int((v == 0).sum()),
                'observed_mean': float(v.mean()) if len(v) else None,
                'observed_p99': float(np.quantile(v, .99)) if len(v) else None})
    result = pd.DataFrame(rows)
    return result


def length_decision(comparison, cfg):
    train = comparison.loc[comparison.split.eq('train')]
    best = train.sort_values(['retained_observations', 'length_samples'], ascending=[False, True]).iloc[0]
    return {'selection_scope': 'training split only; validation/test summaries do not choose settings',
        'criterion': 'maximum retained training observations under identical quality rules; shorter length breaks ties',
        'recommended_samples': int(best.length_samples), 'configured_samples': int(cfg['window_samples']),
        'configuration_matches_recommendation': int(best.length_samples) == cfg['window_samples'],
        'minimum_tail_rule': 'ceil(length * 0.5); same padding fraction for every candidate',
        'fixed_controls': 'same measurement dates, splits, 30-minute purge, raw values, masks, 80% observed and max missing run 2',
        'limitations': 'retention-based preparation choice, not optimal prediction horizon or model accuracy; raw samples are not downsampled'}


def sharp_metrics(d, col, methods):
    """All methods share finite time points; adjacent pairs never bridge streams/splits/gaps.
    Caller separates unit contexts. Raw state changes are assessed only when both states
    are known. Duplicate-conflict boundaries are excluded from adjacent-pair statistics.
    """
    d = d.sort_values(['stream_id', 'split', 'time']).reset_index(drop=True)
    x = d[col].to_numpy(float)
    outputs = {method: d[col+'__'+method].to_numpy(float) for method in methods}
    common = np.isfinite(x)
    for y in outputs.values(): common &= np.isfinite(y)
    adjacent = (d.stream_id.eq(d.stream_id.shift()) & d.split.eq(d.split.shift())
                & d.time.diff().dt.total_seconds().eq(60)).to_numpy()
    adjacent &= ~d.conflict.to_numpy(bool) & ~d.conflict.shift(fill_value=True).to_numpy(bool)
    pairs = adjacent & common & np.r_[False, common[:-1]]
    dx = np.r_[np.nan, np.diff(x)]
    threshold = float(np.quantile(np.abs(dx[pairs]), .9)) if pairs.any() else np.nan
    sharp = pairs & (np.abs(dx) >= threshold) & (np.abs(dx) > 0)
    transition = np.zeros(len(d), bool)
    if col == '움직임지수':
        state = d[['재실', '이탈', '자세']].astype('string')
        known = state.notna().all(axis=1) & state.shift().notna().all(axis=1)
        transition = (known & state.ne(state.shift()).fillna(False).any(axis=1)).to_numpy(bool) & adjacent
    raw_rms = float(np.sqrt(np.mean(dx[pairs]**2))) if pairs.any() else np.nan
    rows = []
    for method, y in outputs.items():
        dy = np.r_[np.nan, np.diff(y)]
        rms = float(np.sqrt(np.mean(dy[pairs]**2))) if pairs.any() else np.nan
        peak_changes, range_changes, locations = [], [], []
        for _, g in d.groupby(['stream_id', 'split'], sort=True):
            ids = g.index.to_numpy(); ids = ids[common[ids]]
            if len(ids) < 2: continue
            a, b = x[ids], y[ids]
            peak_changes.append(float(b.max()-a.max()))
            range_changes.append(float(np.ptp(b)-np.ptp(a)))
            locations.append(abs((d.time.iloc[ids[np.argmax(b)]]-d.time.iloc[ids[np.argmax(a)]]).total_seconds()/60))
        t = transition & pairs & (np.abs(dx) > 0)
        rows.append({'method': method, 'input_observations': int(np.isfinite(x).sum()),
            'available_outputs': int(np.isfinite(y).sum()), 'common_points': int(common.sum()),
            'common_adjacent_pairs': int(pairs.sum()), 'sharp_threshold': threshold,
            'sharp_pairs': int(sharp.sum()),
            'sharp_change_ratio_median': float(np.median(np.abs(dy[sharp])/np.abs(dx[sharp]))) if sharp.any() else np.nan,
            'raw_diff_rms': raw_rms, 'filtered_diff_rms': rms,
            'diff_rms_ratio': rms/raw_rms if raw_rms > 0 else np.nan,
            'state_change_pairs_available': int(transition.sum()), 'state_change_pairs_compared': int(t.sum()),
            'state_change_ratio_median': float(np.median(np.abs(dy[t])/np.abs(dx[t]))) if t.any() else np.nan,
            'peak_groups_compared': len(peak_changes),
            'median_peak_value_change': float(np.median(peak_changes)) if peak_changes else np.nan,
            'median_range_change': float(np.median(range_changes)) if range_changes else np.nan,
            'median_abs_peak_location_change_minutes': float(np.median(locations)) if locations else np.nan})
    return pd.DataFrame(rows)


def real_signal_metrics(processed):
    frames = []
    for name, d in processed.items():
        columns = ['움직임지수'] if name == 'motion' else ['c05', 'c06', 'c08']
        groups = [('all', d)] if name == 'motion' else [(str(k), g) for k, g in d.groupby('c07', dropna=False)]
        for unit, g in groups:
            for col in columns:
                for suffix in (['', '_observed_run'] if name == 'motion' else ['']):
                    metrics = sharp_metrics(g, col, [method+suffix for method in CAUSAL])
                    metrics.insert(0, 'unit_context', unit); metrics.insert(0, 'column', col); metrics.insert(0, 'table', name)
                    metrics.insert(3, 'boundary_policy', 'observed_run' if suffix else 'strict_context')
                    frames.append(metrics)
    return pd.concat(frames, ignore_index=True)


def label_readiness(history, m):
    """Audit source/status/time, but never turn risk records into approved targets."""
    h = history.copy()
    observed = m.loc[m['움직임지수'].notna() & m.split.ne('purged'), ['patient', 'time']]
    by_patient = {patient: g.time.sort_values().astype('int64').to_numpy() for patient, g in observed.groupby('patient')}
    h['interval_valid'] = h['시작'].notna() & h['종료'].notna() & h['종료'].ge(h['시작'])
    h['confirmed_manager'] = h['검토상태'].eq('확정') & h['판정출처'].eq('관리자판정')
    h['binary_value_known'] = h['판정'].astype('string').isin(['0', '1'])
    overlaps = []
    for _, row in h.iterrows():
        times = by_patient.get(row['환자번호'], np.array([], dtype=np.int64))
        if not row.interval_valid or not len(times): overlaps.append(False); continue
        start, end = row['시작'].value, row['종료'].value
        i = np.searchsorted(times, start, side='left')
        overlaps.append(bool(i < len(times) and times[i] <= end))
    h['has_observed_point_in_interval'] = overlaps
    h['review_candidate'] = h.interval_valid & h.confirmed_manager & h.binary_value_known & h.has_observed_point_in_interval
    h['approved_for_training'] = False
    h['approval_blocker'] = 'event meaning, exact time, prediction horizon and device linkage require confirmation; candidate is not a target'
    h['interval_convention'] = 'closed interval for review only; exact timestamps, not whole-day expansion'
    h['date_assumption'] = 'legacy label dates retain month-first normalization; no sensor-month coercion; confirm ambiguous dates before approval'
    rows = [{'metric': key, 'rows': int(h[key].sum())} for key in ['interval_valid', 'confirmed_manager', 'binary_value_known', 'has_observed_point_in_interval', 'review_candidate', 'approved_for_training']]
    return h, pd.DataFrame([{'metric': 'all_label_records', 'rows': len(h)}, *rows])


def write_evidence(root, processed, cfg, history):
    root = Path(root)
    comparison = length_comparison(processed['motion'], cfg)
    comparison.to_csv(root/'summary/window_length_comparison.csv', index=False)
    (root/'summary/window_length_decision.json').write_text(json.dumps(length_decision(comparison, cfg), ensure_ascii=False, indent=2))
    real_signal_metrics(processed).to_csv(root/'summary/real_signal_preservation.csv', index=False)
    states = []
    for table, d in processed.items():
        for column in (['움직임지수'] if table == 'motion' else ['c05', 'c06', 'c08']):
            for state, count in d[column+'__ma3_status'].value_counts().items():
                states.append({'table': table, 'column': column, 'status': state, 'rows': int(count)})
    pd.DataFrame(states).to_csv(root/'summary/filter_startup_status.csv', index=False)
    detail, summary = label_readiness(history, processed['motion'])
    detail.to_csv(root/'audit/label_readiness.csv.gz', index=False)
    summary.to_csv(root/'summary/label_readiness.csv', index=False)
