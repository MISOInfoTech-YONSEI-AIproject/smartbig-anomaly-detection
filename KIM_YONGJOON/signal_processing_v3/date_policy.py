"""Period-constrained measurement dates; raw text and rejected dates stay auditable.

The period is a user-specified sample assumption, not an instrument specification.
Registry/event/label dates retain their own normalization; no month is overwritten.
"""
from datetime import datetime
import re
import pandas as pd


def parse_measurement_date(value, period='2026-06', timezone='Asia/Seoul'):
    text = str(value).strip()
    if text.lower() in {'', 'nan', 'none', '<na>', 'null', 'n/a', '#n/a', '-', '..', '미상'}:
        return pd.NaT, 'missing', ''
    text = re.sub(r'\s+KST$', '', text).strip()
    candidates = set()
    slash = re.fullmatch(r'(\d{1,2})/(\d{1,2})/(\d{4}|\d{2})(.*)', text)
    if slash:
        # Resolve the century by the explicitly selected sample year, never %y's pivot.
        year = int(slash[3])
        if len(slash[3]) == 2:
            year += (int(period[:4]) // 100) * 100
        tail = slash[4]
        for month, day in [(int(slash[1]), int(slash[2])), (int(slash[2]), int(slash[1]))]:
            for fmt in ('%Y-%m-%d', '%Y-%m-%d %H:%M', '%Y-%m-%d %H:%M:%S'):
                try:
                    candidates.add(datetime.strptime(f'{year}-{month}-{day}{tail}', fmt))
                except ValueError:
                    pass
    else:
        for fmt in ('%Y-%m-%d %H:%M:%S', '%Y/%m/%d %H:%M:%S',
                    '%Y-%m-%d %H:%M', '%Y/%m/%d %H:%M', '%Y.%m.%d %H:%M',
                    '%Y%m%d%H%M', '%Y-%m-%d', '%Y/%m/%d', '%Y.%m.%d'):
            try:
                candidates.add(datetime.strptime(text, fmt))
            except ValueError:
                pass
    in_period = sorted(x for x in candidates if x.strftime('%Y-%m') == period)
    candidate_text = '|'.join(x.isoformat() for x in sorted(candidates))
    if len(in_period) == 1:
        reason = 'resolved_by_sample_period' if len(candidates) > 1 or (slash and len(slash[3]) == 2) else 'unambiguous_in_period'
        return pd.Timestamp(in_period[0]).tz_localize(timezone), reason, candidate_text
    reason = 'ambiguous_within_period' if len(in_period) > 1 else ('outside_sample_period' if candidates else 'invalid_format_or_date')
    return pd.NaT, reason, candidate_text


def normalize_with_period(raw, base, cfg):
    """Replace only measurement-date normalization and its corresponding audit entries."""
    clean, audit, flags = base.normalize(raw, base.DEFAULT)
    period = cfg['measurement_period']
    pd.Period(period, freq='M')  # Fail early on malformed configuration.
    details, summary = [], []
    for table, column in [('motion', '측정일시'), ('gateway', 'c04')]:
        source = raw[table][column].astype('string')
        parsed = {str(v): parse_measurement_date(v, period, base.DEFAULT['timezone']) for v in source.unique()}
        records = [parsed[str(v)] for v in source]
        after = pd.Series(pd.DatetimeIndex([v[0] for v in records], tz=base.DEFAULT['timezone']), index=source.index)
        reasons = pd.Series([v[1] for v in records], index=source.index)
        old = clean[table][column].copy()
        clean[table][column] = after
        detail = pd.DataFrame({'table': table, 'column': column, 'row_id': raw[table]['_row_id'],
            'source_row': raw[table]['_source_row'], 'raw_date': source,
            'previous_month_first': old.astype('string'), 'parsed_date': after.astype('string'),
            'candidates': [v[2] for v in records], 'reason': reasons,
            'accepted_for_alignment': after.notna(),
            'changed_from_previous_policy': ~(old.eq(after) | (old.isna() & after.isna()))})
        details.append(detail)
        keep = ~(audit.table.eq(table) & audit.column.eq(column))
        audit = audit.loc[keep]
        replacement = detail.rename(columns={'raw_date': 'before', 'parsed_date': 'after'}).copy()
        replacement['stage'] = 'measurement_period_normalize'
        audit = pd.concat([audit, replacement[audit.columns]], ignore_index=True)
        flags = flags.loc[~(flags.table.eq(table) & flags.column.eq(column))]
        flagged = detail.loc[reasons.ne('unambiguous_in_period'), ['table', 'row_id', 'column', 'reason']]
        flags = pd.concat([flags, flagged], ignore_index=True)
        # General duplicate flags above describe legacy normalization only. Recompute them
        # for this table so the audit cannot contradict the actual alignment timestamps.
        flags = flags.loc[~(flags.table.eq(table) & flags.reason.str.contains('duplicate', case=False, na=False))]
        d = clean[table]
        content = [c for c in d if not c.startswith('_')]
        seq = 'NO' if table == 'motion' else 'c01'
        good = d[base.KEYS[table]].notna().all(axis=1)
        for reason, mask in [
            ('normalized_exact_duplicate_candidate_preserved', d.duplicated(content, keep=False)),
            ('duplicate_entity_time_candidate_preserved', good & d.duplicated(base.KEYS[table], keep=False)),
            ('duplicate_payload_ignoring_sequence_preserved', d.duplicated([c for c in content if c != seq], keep=False))]:
            extra = pd.DataFrame({'table': table, 'row_id': d.loc[mask, '_row_id'], 'column': '*', 'reason': reason})
            flags = pd.concat([flags, extra], ignore_index=True)
        for reason, g in detail.groupby('reason', sort=True):
            summary.append({'table': table, 'column': column, 'sample_period': period, 'reason': reason,
                'rows': len(g), 'accepted_rows': int(g.accepted_for_alignment.sum()),
                'changed_from_previous_policy': int(g.changed_from_previous_policy.sum())})
    return clean, audit, flags, pd.concat(details, ignore_index=True), pd.DataFrame(summary)
