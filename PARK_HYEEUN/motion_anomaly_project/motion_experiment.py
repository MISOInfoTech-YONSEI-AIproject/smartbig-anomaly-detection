"""Masked motion feature extraction and five unsupervised baselines."""
from __future__ import annotations
import argparse
import json
import platform
import time
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

MODELS = ['isolation_forest', 'lof', 'one_class_svm', 'pca', 'autoencoder']
META = ['window_id', 'patient_id', 'split', 'sequence_id', 'start', 'end']


def valid_signal(part, name):
    values = pd.to_numeric(part[name], errors='coerce').to_numpy(float).copy()
    mask = pd.to_numeric(part[name + '_mask'], errors='coerce')
    if not mask.isin([0, 1]).all():
        raise ValueError(f'{name}_mask must contain only 0/1')
    values[(mask.to_numpy() != 1) | ~np.isfinite(values)] = np.nan
    return values


def longest(flags):
    best = run = 0
    for value in flags:
        run = run + 1 if value else 0
        best = max(best, run)
    return best


def describe(values, prefix):
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    keys = ['mean', 'std', 'min', 'max', 'median', 'q10', 'q25', 'q75',
            'q90', 'iqr', 'range', 'rms', 'mean_abs', 'sum', 'energy', 'skew', 'kurtosis']
    if len(x) == 0:
        return {prefix + k: np.nan for k in keys}
    q10, q25, q75, q90 = np.quantile(x, [.1, .25, .75, .9])
    sd = x.std()
    values = [x.mean(), sd, x.min(), x.max(), np.median(x), q10, q25,
              q75, q90, q75-q25, np.ptp(x), np.sqrt(np.mean(x*x)),
              np.mean(abs(x)), x.sum(), np.sum(x*x),
              np.mean(((x-x.mean())/sd)**3) if len(x) >= 3 and sd > 0 else np.nan,
              np.mean(((x-x.mean())/sd)**4)-3 if len(x) >= 4 and sd > 0 else np.nan]
    # A single observation has no useful estimate of variability.
    if len(x) < 2:
        values[1] = np.nan
    return dict(zip([prefix+k for k in keys], map(float, values)))


def extract(part, low, high):
    x = valid_signal(part, 'motion_index')
    ok = np.isfinite(x)
    result = describe(x, 'motion_')
    # Gaps remain NaN; differencing never joins observations across missing rows.
    d = np.diff(x)
    result.update(describe(d, 'delta_'))
    result.update(describe(np.diff(x, n=2), 'accel_'))
    observed = x[ok]
    finite_d = d[np.isfinite(d)]
    for name, flag in [('zero', ok & (x == 0)), ('low', ok & (x <= low)),
                       ('high', ok & (x >= high))]:
        result[name+'_fraction'] = float(flag.sum()/ok.sum()) if ok.any() else np.nan
        result[name+'_max_run'] = float(longest(flag)) if ok.any() else np.nan
    result['increase_fraction'] = float(np.mean(finite_d > 0)) if len(finite_d) else np.nan
    result['decrease_fraction'] = float(np.mean(finite_d < 0)) if len(finite_d) else np.nan
    low_state, high_state = x <= low, x >= high
    paired = ok[1:] & ok[:-1]
    result['low_transition_count'] = float(np.sum((low_state[1:] != low_state[:-1]) & paired))
    result['high_transition_count'] = float(np.sum((high_state[1:] != high_state[:-1]) & paired))
    # Peak requires three observed consecutive points, strict local maximum.
    peaks = (ok[1:-1] & ok[:-2] & ok[2:] & (x[1:-1] > x[:-2])
             & (x[1:-1] > x[2:]) & (x[1:-1] >= high))
    result['high_peak_count'] = float(peaks.sum())
    result['high_peak_mean'] = float(x[1:-1][peaks].mean()) if peaks.any() else np.nan
    t = np.arange(len(x), dtype=float)
    result['trend_slope'] = float(np.polyfit(t[ok], observed, 1)[0]) if ok.sum() >= 3 else np.nan
    first, last = x[:10], x[-10:]
    result['last_first_mean_difference'] = (float(np.nanmean(last)-np.nanmean(first))
        if np.isfinite(first).sum() >= 3 and np.isfinite(last).sum() >= 3 else np.nan)
    for name in ['motion_residual_ma3', 'immobility_raw']:
        if name in part and name+'_mask' in part:
            result.update(describe(valid_signal(part, name), name+'_'))
    if 'immobility_raw' in part and 'immobility_raw_mask' in part:
        imm = valid_signal(part, 'immobility_raw')
        result['immobility_decrease_count'] = float(np.sum(np.diff(imm) < 0))
        result['immobility_last'] = float(imm[-1]) if np.isfinite(imm[-1]) else np.nan
    result['quality_motion_valid_fraction'] = float(ok.mean())
    result['quality_motion_missing_max_run'] = float(longest(~ok))
    result['quality_motion_conflict_fraction'] = (float(part.motion_conflict.mean())
        if 'motion_conflict' in part else np.nan)
    return result


def prepare(data_path):
    path = Path(data_path)
    df = pd.read_parquet(path) if path.suffix.lower() == '.parquet' else pd.read_csv(path, low_memory=False)
    required = ['patient_id', 'timestamp', 'split', 'sequence_id', 'motion_index', 'motion_index_mask']
    missing = set(required)-set(df)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    if df[required[:4]].isna().any().any():
        raise ValueError('Missing identifiers/timestamps/splits')
    # UTC preserves elapsed time; output timestamps explicitly carry timezone.
    df['timestamp'] = pd.to_datetime(df.timestamp, utc=True, errors='raise')
    if df.duplicated(['patient_id', 'timestamp']).any():
        raise ValueError('Duplicate patient/timestamp')
    if not df.split.isin(['train', 'validation', 'test']).all():
        raise ValueError('Unknown split')
    for identifier in ['patient_id', 'device_id', 'split_group_id']:
        if identifier in df:
            known = df[identifier].notna() & df[identifier].astype(str).str.strip().ne('')
            if df.loc[known].groupby(identifier).split.nunique().gt(1).any():
                raise ValueError(f'{identifier} overlaps splits')
    numeric = pd.to_numeric(df.motion_index, errors='coerce')
    if not df.motion_index_mask.isin([0, 1]).all():
        raise ValueError('Invalid motion mask')
    if (df.motion_index_mask.eq(1) & ~np.isfinite(numeric)).any():
        raise ValueError('Motion mask=1 contains invalid value')
    for flag in [c for c in df if c.startswith('motion_conflict')]:
        if not df[flag].isin([0, 1]).all():
            raise ValueError(f'Invalid conflict flag: {flag}')
    if 'motion_conflict_motion_index' in df:
        if (df.motion_conflict_motion_index.eq(1) & df.motion_index_mask.ne(0)).any():
            raise ValueError('Conflicted motion value must be masked')
    df = df.sort_values(['patient_id', 'timestamp'], kind='stable').reset_index(drop=True)
    changed = df[['patient_id', 'split', 'sequence_id']].ne(df[['patient_id', 'split', 'sequence_id']].shift()).any(axis=1)
    gap = df.timestamp.diff().dt.total_seconds().ne(60)
    df['_segment'] = (changed | gap).cumsum()
    windows = []
    for _, group in df.groupby('_segment', sort=False):
        for start in range(0, len(group)-29, 30):
            p = group.iloc[start:start+30]
            x = valid_signal(p, 'motion_index')
            valid = np.isfinite(x)
            if valid.sum() >= 24 and longest(~valid) <= 2:
                windows.append(p)
    if not windows:
        raise ValueError('No windows pass criterion 2')
    # Thresholds fitted on selected Train observations only, without overlapping rows.
    train = [valid_signal(p, 'motion_index') for p in windows if p.split.iloc[0] == 'train']
    if not train:
        raise ValueError('No Train windows')
    train_values = np.concatenate(train)
    low, high = np.nanquantile(train_values, [.25, .9])
    rows = []
    for i, part in enumerate(windows):
        row = dict(window_id=f'motion_{i+1:07d}', patient_id=part.patient_id.iloc[0],
                   split=part.split.iloc[0], sequence_id=part.sequence_id.iloc[0],
                   start=part.timestamp.iloc[0].isoformat(), end=part.timestamp.iloc[-1].isoformat())
        row.update(extract(part, low, high))
        rows.append(row)
    return df, windows, pd.DataFrame(rows), {'low_q25': float(low), 'high_q90': float(high)}


def fit_score(name, train, target, seed):
    if name == 'isolation_forest':
        model = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1)
    elif name == 'lof':
        model = LocalOutlierFactor(n_neighbors=min(20, len(train)-1), novelty=True, n_jobs=-1)
    elif name == 'one_class_svm':
        model = OneClassSVM(kernel='rbf', gamma='scale', nu=.05)
    elif name == 'pca':
        model = PCA(n_components=.95, svd_solver='full')
    else:
        # Self reconstruction with a bottleneck, not a supervised clinical predictor.
        width = max(8, min(64, train.shape[1]))
        model = MLPRegressor(hidden_layer_sizes=(width, max(2, width//4), width),
                             activation='relu', max_iter=300, early_stopping=True,
                             validation_fraction=.15, n_iter_no_change=20,
                             batch_size=min(64, max(2, len(train)//2)), random_state=seed)
    start = time.perf_counter()
    if name == 'autoencoder':
        model.fit(train, train)
    else:
        model.fit(train)
    fit_seconds = time.perf_counter()-start
    start = time.perf_counter()
    if name == 'pca':
        score = np.mean((target-model.inverse_transform(model.transform(target)))**2, axis=1)
    elif name == 'autoencoder':
        score = np.mean((target-model.predict(target))**2, axis=1)
    else:
        score = -model.score_samples(target)
    if not np.isfinite(score).all():
        raise ValueError(f'{name}: nonfinite score')
    return score, fit_seconds, time.perf_counter()-start


def top_indices(score, fraction):
    count = max(1, int(np.ceil(len(score)*fraction)))
    # Stable tie break by window order; exact top fraction rather than threshold ties.
    return np.argsort(-score, kind='stable')[:count]


def run(data, out, include_test=False, top_fraction=.05, seed=42):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df, windows, table, thresholds = prepare(data)
    table.to_csv(out/'features.csv', index=False)
    candidates = [c for c in table if c not in META and not c.startswith('quality_')]
    train_frame = table.loc[table.split.eq('train'), candidates]
    usable = [c for c in candidates if train_frame[c].notna().mean() >= .5 and train_frame[c].nunique() > 1]
    if not usable:
        raise ValueError('No usable features')
    dictionary = []
    for c in table.columns:
        if c not in META:
            dictionary.append({'feature': c, 'included': c in usable,
                'train_valid_fraction': float(table.loc[table.split.eq('train'), c].notna().mean()),
                'role': 'quality audit only' if c.startswith('quality_') else 'model candidate',
                'excluded_reason': '' if c in usable else ('quality audit only' if c.startswith('quality_') else 'Train coverage <50% or constant')})
    pd.DataFrame(dictionary).to_csv(out/'feature_dictionary.csv', index=False)
    imputer = SimpleImputer(strategy='median')
    scaler = StandardScaler()
    train = scaler.fit_transform(imputer.fit_transform(train_frame[usable]))
    if len(train) < 20:
        raise ValueError('At least 20 Train windows required for this comparison')
    config = dict(seed=seed, top_fraction=top_fraction, thresholds=thresholds,
                  selected_features=usable, imputer_median=imputer.statistics_.tolist(),
                  scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(),
                  feature_fit_split='train', window_length=30, stride=30,
                  selection='valid motion >=24 and missing max run <=2',
                  patient_count=int(df.patient_id.nunique()), selected_windows=table.split.value_counts().to_dict(),
                  python=platform.python_version(), sklearn=sklearn.__version__,
                  label_status='unconfirmed; no clinical performance metrics',
                  model_parameters={'isolation_forest': '200 trees', 'lof': 'neighbors=min(20,n_train-1), novelty=True',
                  'one_class_svm': 'rbf, gamma=scale, nu=0.05', 'pca': '95% explained variance, full SVD',
                  'autoencoder': 'MLP identity target, relu, symmetric bottleneck, 300 iterations, early stopping'},
                  source_path=str(data), test_evaluated=include_test)
    (out/'experiment_config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    metrics = []
    for split in ['validation'] + (['test'] if include_test else []):
        mask = table.split.eq(split)
        if not mask.any():
            raise ValueError(f'No {split} windows')
        target = scaler.transform(imputer.transform(table.loc[mask, usable]))
        scored = table.loc[mask, META + [c for c in table if c.startswith('quality_')]].reset_index(drop=True)
        tops = {}
        for name in MODELS:
            score, fit_time, score_time = fit_score(name, train, target, seed)
            second, _, _ = fit_score(name, train, target, seed+1)
            top, repeat = top_indices(score, top_fraction), top_indices(second, top_fraction)
            union = set(top) | set(repeat)
            jaccard = len(set(top) & set(repeat))/len(union)
            tops[name] = set(top)
            scored[name+'_score'] = score
            scored[name+'_top'] = False
            scored.loc[top, name+'_top'] = True
            quality = scored.loc[top, 'quality_motion_valid_fraction'].mean()
            metrics.append(dict(split=split, model=name, fit_seconds=fit_time,
                                score_seconds=score_time, top_count=len(top),
                                seed_top_jaccard=jaccard,
                                top_motion_valid_fraction=quality,
                                all_motion_valid_fraction=scored.quality_motion_valid_fraction.mean(),
                                top_conflict_fraction=scored.loc[top, 'quality_motion_conflict_fraction'].mean(),
                                all_conflict_fraction=scored.quality_motion_conflict_fraction.mean()))
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.hist(score, bins=min(40, max(5, len(score)//5)))
            ax.set(xlabel='Anomaly score (higher = more unusual)', ylabel='Window count', title=f'{name}: {split}')
            fig.tight_layout(); fig.savefig(out/f'{split}_{name}_scores.png', dpi=140); plt.close(fig)
            # Inspect top three and median-score example with missing positions preserved.
            global_rows = np.flatnonzero(mask.to_numpy())
            chosen = list(top[:3]) + [int(np.argsort(score, kind='stable')[len(score)//2])]
            fig, axes = plt.subplots(len(chosen), 1, figsize=(10, 2.5*len(chosen)), squeeze=False)
            for ax, idx in zip(axes[:, 0], chosen):
                part = windows[global_rows[idx]]
                ax.plot(np.arange(30), valid_signal(part, 'motion_index'), marker='.', label='valid motion')
                ax.set(title=f'{scored.window_id.iloc[idx]} | score={score[idx]:.4g}', xlabel='Minute index', ylabel='Motion index')
                ax.set_ylim(-.05, 1.05)
            fig.tight_layout(); fig.savefig(out/f'{split}_{name}_waveforms.png', dpi=140); plt.close(fig)
        scored.to_csv(out/f'{split}_scores.csv', index=False)
        review = scored.loc[scored[[name+'_top' for name in MODELS]].any(axis=1)].copy()
        review['review_pattern'] = ''; review['review_notes'] = ''
        review.to_csv(out/f'{split}_review_candidates.csv', index=False)
        overlap = pd.DataFrame(index=MODELS, columns=MODELS, dtype=float)
        for a in MODELS:
            for b in MODELS:
                overlap.loc[a, b] = len(tops[a]&tops[b])/len(tops[a]|tops[b])
        overlap.to_csv(out/f'{split}_top_overlap.csv')
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(overlap.to_numpy(float), vmin=0, vmax=1)
        ax.set_xticks(range(5), MODELS, rotation=40, ha='right'); ax.set_yticks(range(5), MODELS)
        fig.colorbar(im, ax=ax, label='Top-set Jaccard overlap')
        fig.tight_layout(); fig.savefig(out/f'{split}_overlap.png', dpi=140); plt.close(fig)
    pd.DataFrame(metrics).to_csv(out/'comparison.csv', index=False)
    (out/'RESULTS_README.md').write_text('''# 결과 해석\n\n실제 입력 데이터로 생성한 비지도 이상탐지 결과입니다. 점수가 높을수록 특이한 후보입니다.\n모델별 원점수의 크기를 서로 비교하지 마세요. 상위 비율은 설정값이며 실제 위험 유병률이 아닙니다.\ncomparison.csv에는 속도, 두 시드 간 상위 후보 안정성, 품질 편향 지표가 있습니다.\nLOF·SVM·PCA는 이 설정에서 결정적이므로 시드 안정성 1이 좋은 성능을 증명하지 않습니다.\nTest는 설정을 확정한 뒤 한 번 확인하세요. 재실행은 같은 경로 파일을 덮어씁니다.\n최종 모델은 review_candidates.csv의 공통 검토와 품질 편향·속도·안정성을 함께 보고 선정하세요.\n임상 정답 라벨이 없으므로 정확도/F1/AUROC 또는 임상적 우수성을 산출하지 않습니다.\nfeatures.csv와 scores.csv에는 환자 식별 정보가 있으므로 GitHub에 자동 업로드하지 마세요.\n''', encoding='utf-8')
    print(f'Completed: {len(table)} windows, {len(usable)} selected features. Results: {out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', default='results/baseline')
    parser.add_argument('--include-test', action='store_true')
    parser.add_argument('--top-fraction', type=float, default=.05)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.top_fraction < 1:
        parser.error('--top-fraction must be between 0 and 1')
    run(args.data, args.out, args.include_test, args.top_fraction, args.seed)
