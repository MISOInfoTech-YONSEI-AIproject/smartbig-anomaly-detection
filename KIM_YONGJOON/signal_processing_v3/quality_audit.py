"""Saved-input audits; feature choices use training data only, never test scores."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
try:
    from .filters import max_missing_run
except ImportError:
    from filters import max_missing_run


def patient_overlap(metadata):
    sets = {s: set(metadata.loc[metadata.split.eq(s), 'patient'])
            for s in ('train', 'validation', 'test')}
    return pd.DataFrame([{'split_a': a, 'split_b': b,
                          'patients_a': len(sets[a]), 'patients_b': len(sets[b]),
                          'overlapping_patients': len(sets[a] & sets[b])}
                         for a, b in itertools.combinations(sets, 2)])


def require_patient_disjoint(metadata):
    overlap = patient_overlap(metadata)
    if overlap.overlapping_patients.any():
        raise ValueError('Patient overlap exists. This chronological export cannot be used as a fully patient-disjoint evaluation; rebuild patient-group splits first.')


def compare_window_policies(root, metadata):
    """Same time grid/splits/window thresholds; independently compare selection."""
    root = Path(root)
    cfg = json.loads((root / 'config_used.json').read_text())
    m = pd.read_csv(root / 'signals/motion_signals.csv.gz', dtype={'patient': str})
    m['time'] = pd.to_datetime(m.time)
    records, samples = [], []
    policies = [('legacy_row_reject', True, True), ('row_mask_keep_window', True, False)]
    if cfg['duplicate_policy'] == 'field_mask':
        policies.append(('field_mask_keep_window', False, False))
        if cfg['reject_conflicted_windows']:
            policies.append(('field_mask_reject_window', False, True))
    for (stream, split), g in m.groupby(['stream_id', 'split'], sort=True):
        if split == 'purged': continue
        blocks = g.time.diff().dt.total_seconds().ne(cfg['grid_seconds']).cumsum()
        for _, seg in g.groupby(blocks):
            for start in range(0, len(seg), cfg['stride_samples']):
                part = seg.iloc[start:start+cfg['window_samples']]
                for policy, mask_all, reject_conflict in policies:
                    raw = part['움직임지수'].to_numpy(float).copy()
                    if mask_all: raw[part.conflict.to_numpy()] = np.nan
                    ok = (len(raw) >= cfg['minimum_real_samples'] and
                          np.isfinite(raw).mean() >= cfg['minimum_observed_fraction'] and
                          max_missing_run(raw) <= cfg['maximum_missing_run'] and
                          not (reject_conflict and part.conflict.any()))
                    records.append({'policy': policy, 'stream_id': stream, 'split': split,
                                    'start': part.time.iloc[0].isoformat(), 'accepted': bool(ok),
                                    'real_samples': len(raw), 'observed_samples': int(np.isfinite(raw).sum()),
                                    'conflict_samples': int(part.conflict.sum()),
                                    'retained_consensus_samples': int((part.conflict.to_numpy() & np.isfinite(raw)).sum())})
                    if ok:
                        samples.append({'policy': policy, 'split': split, 'values': raw[np.isfinite(raw)]})
    r = pd.DataFrame(records)
    r.to_csv(root / 'audit/window_policy_decisions.csv.gz', index=False)
    rows = []
    for (policy, split), g in r.groupby(['policy', 'split'], sort=True):
        kept = g.loc[g.accepted]
        vals = [x['values'] for x in samples if x['policy']==policy and x['split']==split]
        v = np.concatenate(vals) if vals else np.array([])
        rows.append({'policy': policy, 'split': split, 'candidates': len(g), 'accepted': len(kept),
                     'rejected': int((~g.accepted).sum()), 'retained_grid_steps': int(kept.real_samples.sum()),
                     'retained_observations': len(v), 'retained_zeros': int((v==0).sum()),
                     'retained_consensus_samples': int(kept.retained_consensus_samples.sum()),
                     'padded_windows': int(kept.real_samples.lt(cfg['window_samples']).sum()),
                     'mean_observed': float(v.mean()) if len(v) else None,
                     'p95_observed': float(np.quantile(v,.95)) if len(v) else None,
                     'p99_observed': float(np.quantile(v,.99)) if len(v) else None})
    pd.DataFrame(rows).to_csv(root / 'summary/conflict_policy_comparison.csv', index=False)
    chosen = 'field_mask_keep_window' if cfg['duplicate_policy']=='field_mask' and not cfg['reject_conflicted_windows'] else (
        'legacy_row_reject' if cfg['reject_conflicted_windows'] else 'row_mask_keep_window')
    if cfg['duplicate_policy']=='field_mask' and cfg['reject_conflicted_windows']:
        chosen = 'field_mask_reject_window'
    keys = ['stream_id', 'split', 'start']
    actual = set(map(tuple, metadata[keys].to_numpy()))
    expected = set(map(tuple, r.loc[r.policy.eq(chosen) & r.accepted, keys].to_numpy()))
    if actual != expected: raise AssertionError('Independent window-policy comparison differs from exported windows')


def audit_inputs(root):
    root = Path(root)
    rows = []
    for split in ('train', 'validation', 'test'):
        with np.load(root / f'model_input/{split}.npz', allow_pickle=False) as a:
            X, M, T = a['X'], a['feature_mask'], a['time_mask']
            names = a['feature_names'].tolist()
            for j, name in enumerate(names):
                available = M[:, :, j] & T
                v = X[:, :, j][available]
                rows.append({'split': split, 'feature': name, 'real_steps': int(T.sum()),
                             'available_steps': len(v), 'availability': len(v) / max(1, T.sum()),
                             'unique_observed_values': len(np.unique(v)),
                             'constant_and_fully_available': bool(len(v) and len(v) == T.sum() and np.unique(v).size == 1)})
    audit = pd.DataFrame(rows)
    audit.to_csv(root / 'summary/accepted_feature_audit.csv', index=False)
    train = audit.loc[audit.split.eq('train')]
    profiles = {
        'full': names,
        'raw_minimal': ['motion_raw', 'observation_age_seconds', 'duplicate_conflict'],
        'compact': ['motion_raw', 'motion_ma3_observed_run', 'motion_residual_observed_run',
                    'observation_age_seconds', 'context_change', 'occupancy', 'exit', 'duplicate_conflict'],
        'train_nonconstant': train.loc[~train.constant_and_fully_available & train.available_steps.gt(0), 'feature'].tolist()
    }
    (root / 'model_input/feature_profiles.json').write_text(json.dumps({
        'selection_scope': 'accepted training windows only; profiles are comparison candidates, not performance winners',
        'profiles': profiles
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    pd.DataFrame([{'profile': k, 'features': len(v), 'values_and_masks': 2 * len(v)}
                  for k, v in profiles.items()]).to_csv(root / 'summary/feature_profiles.csv', index=False)
    meta = pd.read_csv(root / 'model_input/window_metadata.csv.gz', dtype={'patient': str})
    patient_overlap(meta).to_csv(root / 'summary/split_patient_overlap.csv', index=False)
    compare_window_policies(root, meta)
    return audit


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('root'); a = p.parse_args()
    audit_inputs(a.root)
