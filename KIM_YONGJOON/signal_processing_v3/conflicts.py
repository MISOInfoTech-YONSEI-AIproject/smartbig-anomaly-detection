"""Resolve duplicate bins without choosing a winner or inventing measurements."""
import numpy as np
import pandas as pd


def resolve_bins(q, payload, keys, time, name, policy):
    if policy not in ('row_mask', 'field_mask'):
        raise ValueError('duplicate_policy must be row_mask or field_mask')
    group_keys = keys + ['_bin']
    unique = q.drop_duplicates(payload)
    groups = unique.groupby(group_keys, dropna=False, sort=False)
    one = unique.drop_duplicates(group_keys).set_index(group_keys)
    one = one.join(q.groupby(group_keys, dropna=False).size().rename('source_rows'))
    one = one.join(groups.size().rename('versions'))
    one['conflict'] = one.versions.gt(1)
    # Different actual timestamps in one grid bin are an aggregation problem,
    # not duplicate reports of the same measurement. Do not rescue those values.
    timing = groups[time].nunique(dropna=False).gt(1).reindex(one.index)
    one['alignment_time_conflict'] = timing
    columns = [c for c in payload if c not in keys + [time]]
    distinct = groups[columns].nunique(dropna=False).reindex(one.index)
    for col in columns:
        differs = distinct[col].gt(1)  # missing + present also means disagreement
        masked = one.conflict if name == 'gateway' or policy == 'row_mask' else differs | timing
        one['conflict__' + col] = differs
        one['masked__' + col] = masked
        one.loc[masked, col] = pd.NA
    one['masked_fields'] = [','.join(c for c in columns if row['masked__' + c])
                            for _, row in one[['masked__' + c for c in columns]].iterrows()]
    return one, unique


def field_audit(aligned, name):
    """Private per-bin/field actions, including unanimously missing values."""
    parts = []
    a = aligned.loc[aligned.conflict]
    for flag in [c for c in a if c.startswith('conflict__')]:
        col = flag.removeprefix('conflict__')
        p = a[['stream_id', 'time', 'source_rows', 'versions']].copy()
        p['table'] = name
        p['field'] = col
        p['value_conflict'] = a[flag]
        p['masked'] = a['masked__' + col]
        p['retained_nonmissing'] = ~p.masked & a[col].notna()
        p['reason'] = np.select([
            a.alignment_time_conflict, p.value_conflict,
            p.masked, p.retained_nonmissing
        ], ['different_measurement_times_in_bin', 'values_disagree_including_missing',
            'conservative_whole_payload_policy', 'unanimous_nonmissing_retained'],
            default='unanimous_missing_preserved')
        parts.append(p)
    return pd.concat(parts, ignore_index=True)
