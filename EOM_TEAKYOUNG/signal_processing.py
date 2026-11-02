"""기존 정제·분리 표에 적용하는 인과적 신호처리와 고정 길이 입력 생성."""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import welch, lombscargle

SPLITS = ['train', 'validation', 'test']
METHODS = ['raw', 'ma3', 'ma5', 'median3']
FEATURES = ['raw_scaled', 'ma3_scaled', 'raw_missing', 'ma3_missing',
            'age_since_observation_scaled', 'history_available']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def filter_signal(values):
    """현재와 과거만 사용. 결측을 채우지 않고 모든 창 값이 있을 때 계산."""
    s = pd.Series(values, dtype=float)
    return pd.DataFrame({'raw': s, 'ma3': s.rolling(3, min_periods=3).mean(),
                         'ma5': s.rolling(5, min_periods=5).mean(),
                         'median3': s.rolling(3, min_periods=3).median()})


def max_missing_run(mask):
    longest = current = 0
    for missing in mask:
        current = current + 1 if missing else 0
        longest = max(longest, current)
    return longest


def regularize(frame, sensor, cfg):
    """분할·환자·장비·단위 표기 전환·긴 시간 공백에서 구간을 나눈다."""
    keys = ['patient_id_candidate', 'split']
    channels = ['motion_index'] if sensor == 'motion' else ['c05_numeric', 'c06_numeric', 'c08_numeric']
    if sensor == 'gateway':
        keys += ['device_id_candidate']
    state_cols = ['c07_unit_token_unmapped'] if sensor == 'gateway' else []
    d=frame.sort_values(keys+['timestamp_kst']).reset_index(drop=True).copy()
    same=d[keys].astype('string').fillna('<unknown>').eq(d[keys].astype('string').fillna('<unknown>').shift()).all(axis=1)
    gaps=d.timestamp_kst.diff().dt.total_seconds().where(same)
    change=d[state_cols].astype('string').fillna('<unknown>').ne(d[state_cols].astype('string').fillna('<unknown>').shift()).any(axis=1) if state_cols else pd.Series(False,index=d.index)
    block=(~same | gaps.gt(cfg['session_gap_seconds']) | change).astype('int64').cumsum()
    d['session_id']=sensor+'_'+block.astype(str).str.zfill(6)
    # (t-60s,t]를 시각 t로 표시. timestamp가 bin 끝보다 늦은 값은 들어가지 않는다.
    d['timestamp']=d.timestamp_kst.dt.ceil(f"{cfg['grid_seconds']}s")
    d['patient_id']=d.patient_id_candidate
    d['device_id']=d.get('device_id_candidate',pd.Series('not_available',index=d.index))
    d['unit_token']=d.get('c07_unit_token_unmapped',pd.Series('not_defined',index=d.index)).astype('string').fillna('<unknown>')
    d['source_rows']=d.row_key.astype(str)
    d['record_count']=1
    d[channels]=d[channels].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    agg={c:'median' for c in channels}
    agg.update({c:'first' for c in ['patient_id','device_id','split','unit_token']})
    agg.update(record_count='sum',source_rows=lambda x:'|'.join(x))
    grid=d.groupby(['session_id','timestamp'],as_index=False,sort=True).agg(agg)
    delta=grid.groupby('session_id',sort=False).timestamp.diff().dt.total_seconds()
    inserts=[]
    # 긴 공백은 이미 구간을 나눴다. 최대 두 개의 빈 시간 칸만 추가한다.
    for offset in range(1,cfg['session_gap_seconds']//cfg['grid_seconds']):
        missing=grid.loc[delta.gt(offset*cfg['grid_seconds'])].copy()
        missing['timestamp']-=pd.Timedelta(seconds=offset*cfg['grid_seconds'])
        missing[channels]=np.nan; missing['record_count']=0; missing['source_rows']=''
        inserts.append(missing)
    grid=pd.concat([grid]+inserts,ignore_index=True).sort_values(['session_id','timestamp']).reset_index(drop=True)
    result=[]
    for channel in channels:
        long=grid[['timestamp','session_id','patient_id','device_id','split','unit_token','record_count','source_rows']].copy()
        long['sensor'],long['channel']=sensor,channel
        long['raw']=grid[channel].to_numpy(float,na_value=np.nan)
        for n,name,kind in [(3,'ma3','mean'),(5,'ma5','mean'),(3,'median3','median')]:
            rolling=long.raw.rolling(n,min_periods=n)
            value=rolling.mean() if kind=='mean' else rolling.median()
            long[name]=value.where(long.session_id.eq(long.session_id.shift(n-1)))
        last=long.timestamp.where(long.raw.notna()).groupby(long.session_id).ffill()
        long['age_seconds']=(long.timestamp-last).dt.total_seconds()
        result.append(long)
    out=pd.concat(result,ignore_index=True)
    a=gaps.dropna().to_numpy(float)
    profile = {'sensor': sensor, 'input_rows': len(frame), 'sessions': int(block.nunique()),
               'positive_interval_count': int((a > 0).sum()),
               'median_interval_seconds': float(np.median(a[a > 0])),
               'interval_60s_count': int((a == 60).sum()),
               'interval_over_180s_count': int((a > 180).sum()),
               'off_grid_source_rows': int((frame.timestamp_kst.dt.second.ne(0) | frame.timestamp_kst.dt.microsecond.ne(0)).sum())}
    return out, profile


def comparison_metrics(signals):
    rows = []
    for (sensor, channel, split, unit), d in signals.groupby(['sensor', 'channel', 'split', 'unit_token'], dropna=False):
        common = d[METHODS].notna().all(axis=1)
        # 변화량은 같은 session의 연속 시각에서만 비교한다.
        adjacent = d.session_id.eq(d.session_id.shift()) & common & common.shift(fill_value=False)
        adjacent &= d.timestamp.diff().dt.total_seconds().eq(60)
        raw_diff = d.raw.diff().abs()
        next_raw = d.raw.shift(-1)
        prev_raw = d.raw.shift(1)
        neighbors = d.session_id.eq(d.session_id.shift()) & d.session_id.eq(d.session_id.shift(-1))
        peaks = common & neighbors & d.raw.gt(prev_raw) & d.raw.gt(next_raw)
        for method in METHODS:
            current = d[method]
            zero = common & d.raw.eq(0)
            rows.append({'sensor': sensor, 'channel': channel, 'split': split, 'unit_token': unit,
                         'method': method, 'grid_points': len(d), 'available_points': int(current.notna().sum()),
                         'common_points': int(common.sum()), 'common_adjacent_pairs': int(adjacent.sum()),
                         'mean_absolute_change': current.diff().abs().loc[adjacent].mean(),
                         'raw_mean_absolute_change_same_pairs': raw_diff.loc[adjacent].mean(),
                         'mean_absolute_deviation_from_raw': (current-d.raw).abs().loc[common].mean(),
                         'observed_zero_common_count': int(zero.sum()),
                         'observed_zero_positive_output_count': int((zero & current.gt(0)).sum()),
                         'local_max_common_count': int(peaks.sum()),
                         'mean_raw_minus_filtered_at_local_max': (d.raw-current).loc[peaks].mean()})
    return pd.DataFrame(rows)


def cycle_diagnostics(signals, out):
    rows = []
    # 학습 표의 가장 긴 완전 관측 구간만 사용. 단위별로 분리한다.
    for (sensor, channel, unit), d in signals.loc[signals.split.eq('train')].groupby(['sensor', 'channel', 'unit_token']):
        block=(d.session_id.ne(d.session_id.shift()) | d.raw.isna() | d.raw.shift().isna()).astype('int64').cumsum()
        sizes=d.loc[d.raw.notna()].groupby(block).size()
        best=d.loc[block.eq(sizes.idxmax()) & d.raw.notna()] if len(sizes) else None
        n = 0 if best is None else len(best)
        row = dict(sensor=sensor, channel=channel, unit_token=unit, observed_run_points=n,
                   status='insufficient_or_constant', dominant_period_minutes=np.nan, autocorrelation_lag=np.nan,
                   autocorrelation_value=np.nan)
        if n >= 60 and best.raw.std() > 0:
            y = best.raw.to_numpy(float)
            f, power = welch(y, fs=1/60, nperseg=min(256, n), detrend='linear')
            valid = (f > 0) & ((1/np.maximum(f, 1e-15)/60) <= n/3)
            periods = 1/f[valid]/60
            peak = int(np.argmax(power[valid]))
            lag_limit = min(60, n//3)
            acf = np.array([pd.Series(y).autocorr(lag) for lag in range(1, lag_limit+1)])
            lag = int(np.nanargmax(acf))+1
            row.update(status='exploratory_candidate_not_confirmed_cycle', dominant_period_minutes=float(periods[peak]),
                       autocorrelation_lag=lag, autocorrelation_value=float(acf[lag-1]))
            fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
            axes[0].plot(periods, power[valid]); axes[0].set(xlabel='Period (minutes)', ylabel='Power spectral density', title='Longest complete training run')
            axes[1].plot(np.arange(1, len(acf)+1), acf); axes[1].set(xlabel='Lag (minutes)', ylabel='Autocorrelation', title='Exploratory repetition check')
            fig.suptitle(f'{sensor} / {channel} / separate unit group — candidate only')
            fig.tight_layout(); fig.savefig(out/'figures'/f'cycle_{sensor}_{channel}_{len(rows)}.png', dpi=140); plt.close(fig)
        elif sensor=='motion':
            # 결측을 채워 FFT에 넣지 않고, 실제 관측 시각으로 보조 분석한다.
            session_sizes=d.groupby('session_id').raw.count()
            candidate=d.loc[d.session_id.eq(session_sizes.idxmax()) & d.raw.notna()]
            t=(candidate.timestamp-candidate.timestamp.iloc[0]).dt.total_seconds().to_numpy()
            if len(t)>=60 and t[-1]>=120*60 and candidate.raw.std()>0:
                periods=np.linspace(3,t[-1]/60/3,300)
                power=lombscargle(t,candidate.raw.to_numpy(float),2*np.pi/(periods*60),normalize=True,floating_mean=True)
                peak=int(np.argmax(power))
                row.update(status='lomb_scargle_candidate_not_confirmed_cycle',dominant_period_minutes=float(periods[peak]),
                           lomb_observed_points=len(t),lomb_span_minutes=float(t[-1]/60),normalized_peak_power=float(power[peak]))
                fig,ax=plt.subplots(figsize=(8,3.5))
                ax.plot(periods,power); ax.set(xlabel='Candidate period (minutes)',ylabel='Normalized Lomb-Scargle power',
                    title='Observed training timestamps only — no confirmed cycle')
                ax.grid(alpha=.2); fig.tight_layout();fig.savefig(out/'figures/cycle_motion_exploratory.png',dpi=150);plt.close(fig)
        rows.append(row)
    return pd.DataFrame(rows)


def build_sequences(signals, cfg, out):
    motion = signals.loc[signals.sensor.eq('motion')].copy()
    # scaler는 실제 학습 관측과 학습 MA에만 fit. 환자번호는 특징에 넣지 않는다.
    params = {}
    for channel in ['raw', 'ma3']:
        train = motion.loc[motion.split.eq('train'), channel].dropna()
        center = float(train.median())
        q1, q3 = train.quantile([.25, .75])
        scale = float(q3-q1) or 1.0
        params[channel] = {'median': center, 'iqr': scale, 'fit_split': 'train'}
    rows, packs = [], {}
    length, stride = cfg['sequence_steps'], cfg['stride_steps']
    for split in SPLITS:
        arrays, raw_arrays, ma_arrays, masks, metadata = [], [], [], [], []
        candidates = rejected_coverage = rejected_gap = complete = 0
        for sid, g in motion.loc[motion.split.eq(split)].groupby('session_id', sort=False):
            g = g.sort_values('timestamp').reset_index(drop=True)
            for end in range(length-1, len(g), stride):
                candidates += 1
                w = g.iloc[end-length+1:end+1]
                missing = w.raw.isna().to_numpy()
                if 1-missing.mean() < cfg['minimum_coverage']:
                    rejected_coverage += 1; continue
                if max_missing_run(missing) > cfg['maximum_missing_run']:
                    rejected_gap += 1; continue
                raw = w.raw.to_numpy(float)
                ma = w.ma3.to_numpy(float)
                a = np.column_stack([
                    np.nan_to_num((raw-params['raw']['median'])/params['raw']['iqr'], nan=0.0),
                    np.nan_to_num((ma-params['ma3']['median'])/params['ma3']['iqr'], nan=0.0),
                    missing.astype(float), np.isnan(ma).astype(float),
                    w.age_seconds.fillna(0).clip(upper=cfg['session_gap_seconds']).to_numpy()/cfg['session_gap_seconds'],
                    w.age_seconds.notna().to_numpy(float)])
                arrays.append(a.astype(np.float32)); raw_arrays.append(raw); ma_arrays.append(ma); masks.append(missing)
                complete += int(not missing.any() and np.isfinite(ma).all())
                metadata.append({'session_id': sid, 'patient_id': w.patient_id.iloc[0], 'split': split,
                                 'window_start': w.timestamp.iloc[0], 'window_end': w.timestamp.iloc[-1],
                                 'raw_coverage': float(1-missing.mean()), 'ma3_coverage': float(np.isfinite(ma).mean()),
                                 'source_rows': '|'.join(w.source_rows.astype(str)),
                                 'filter_support_start': g.timestamp.iloc[max(0,end-length-1)],
                                 'filter_source_rows': '|'.join(g.source_rows.iloc[max(0,end-length-1):end+1].astype(str))})
        X = np.stack(arrays) if arrays else np.empty((0, length, len(FEATURES)), np.float32)
        assert np.isfinite(X).all() and X.shape[1:] == (length, len(FEATURES))
        packs[split] = X
        # NaN이 있는 관측값 사본도 보존. X의 0 placeholder는 복원값이 아니다.
        np.savez_compressed(out/'private'/f'motion_{split}_sequences.npz', X=X,
                            raw=np.asarray(raw_arrays).reshape(-1, length),
                            ma3=np.asarray(ma_arrays).reshape(-1, length),
                            observed_mask=~np.asarray(masks, dtype=bool).reshape(-1, length))
        pd.DataFrame(metadata, columns=['session_id', 'patient_id', 'split', 'window_start', 'window_end', 'raw_coverage', 'ma3_coverage', 'source_rows','filter_support_start','filter_source_rows']).to_parquet(out/'private'/f'motion_{split}_window_index.parquet', index=False)
        rows.append(dict(split=split, candidate_windows=candidates, excluded_low_coverage=rejected_coverage,
                         excluded_consecutive_missing=rejected_gap, accepted_windows=len(X),
                         fully_observed_raw_and_ma3_windows=complete, steps=length, features=len(FEATURES)))
        assert candidates == rejected_coverage + rejected_gap + len(X)
    (out/'summary/scaler.json').write_text(json.dumps(params, indent=2), encoding='utf-8')
    (out/'summary/input_schema.json').write_text(json.dumps({'features': FEATURES, 'shape': '[windows, 15, 6]',
        'placeholder': 'scaled zero plus separate mask; not an estimated observation',
        'clinical_labels_attached': False, 'scaler_fit': 'train_only'}, ensure_ascii=False, indent=2), encoding='utf-8')
    return pd.DataFrame(rows), packs


def plot_examples(signals, out):
    selections = []
    for (sensor, channel), d in signals.loc[signals.split.eq('train')].groupby(['sensor', 'channel']):
        minimum=20 if sensor=='motion' else 6
        eligible=d.groupby('session_id').raw.transform('size').ge(minimum)
        options = [g for _, g in d.loc[eligible].groupby('session_id') if g.raw.notna().sum() >= minimum-2]
        if not options:
            continue
        # 변화가 큰 예와 결측 예를 정해진 규칙으로 선택한다. 식별자는 그림에 표시하지 않는다.
        for case in (['change','missing'] if sensor=='motion' else ['change']):
            if case == 'change':
                chosen = max(options, key=lambda g: g.raw.diff().abs().max())
                pos = int(np.nanargmax(chosen.raw.diff().abs().fillna(0).to_numpy()))
            else:
                missing_options = [g for g in options if g.raw.isna().any()]
                if not missing_options:
                    continue
                chosen = max(missing_options, key=lambda g: g.raw.isna().sum())
                pos = int(np.flatnonzero(chosen.raw.isna())[0])
            a = max(0, min(pos-20, len(chosen)-60))
            g = chosen.iloc[a:a+90].reset_index(drop=True)
            x = (g.timestamp-g.timestamp.iloc[0]).dt.total_seconds()/60
            fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharex=True, sharey=True)
            axes[0].plot(x, g.raw, '.-', color='#4676a9', ms=4, lw=1, label='Observed')
            axes[1].plot(x, g.raw, '.-', color='0.75', ms=3, lw=.8, label='Observed reference')
            for name, color in [('ma3','#e48832'),('ma5','#52a47d'),('median3','#9867b2')]:
                axes[1].plot(x, g[name], '.-', lw=1.1, ms=3, label=name, color=color)
            for ax in axes:
                for t in x[g.raw.isna()]:
                    ax.axvspan(t-.4, t+.4, color='#e5a5a5', alpha=.3)
                ax.grid(alpha=.2); ax.set_xlabel('Minutes from start'); ax.legend(fontsize=8)
            axes[0].set_title('Before: aligned observations'); axes[1].set_title('After: causal smoothing candidates')
            axes[0].set_ylabel(f'{channel} (source unit unconfirmed)')
            fig.suptitle(f'{sensor} / {channel} / {case} example — same time and value scales')
            fig.tight_layout(); name=f'before_after_{sensor}_{channel}_{case}.png'
            fig.savefig(out/'figures'/name,dpi=150); plt.close(fig)
            selections.append({'figure':name, 'session_id':chosen.session_id.iloc[0], 'start':str(g.timestamp.iloc[0]), 'end':str(g.timestamp.iloc[-1])})
    pd.DataFrame(selections).to_csv(out/'private/figure_selection.csv', index=False)


def synthetic_benchmark(out, seed):
    """정답이 있는 보조 실험. 실제 센서의 노이즈와 같다는 뜻은 아니다."""
    rng = np.random.default_rng(seed)
    t = np.arange(360)
    truth = .25 + .15*np.sin(2*np.pi*t/60)
    truth[150:180] += .4
    noisy = truth + rng.normal(0, .06, len(t))
    noisy[[60, 220, 300]] += [.8, -.7, .8]
    d = filter_signal(noisy)
    common = d[METHODS].notna().all(axis=1).to_numpy()
    metrics = [{'method':m, 'mae_to_known_synthetic_truth':float(np.abs(d.loc[common,m]-truth[common]).mean()),
                'value_at_step_start':float(d.loc[150,m]), 'truth_at_step_start':float(truth[150])} for m in METHODS]
    fig, axes = plt.subplots(1,2,figsize=(12,3.8),sharey=True)
    axes[0].plot(t, noisy,lw=.8,label='Synthetic noisy input'); axes[0].plot(t,truth,lw=1.5,label='Known truth')
    for m in ['ma3','ma5','median3']:axes[1].plot(t,d[m],lw=1,label=m)
    axes[1].plot(t,truth,'k--',label='Known truth')
    for ax in axes:ax.set_xlabel('Synthetic minute'); ax.legend(fontsize=8); ax.grid(alpha=.2)
    axes[0].set_title('Before'); axes[1].set_title('After — smoothing also changes step response')
    fig.suptitle('Synthetic benchmark only; not patient measurements'); fig.tight_layout()
    fig.savefig(out/'figures/synthetic_before_after.png',dpi=150); plt.close(fig)
    return pd.DataFrame(metrics)


def run(learning_dir, output_dir, config_path):
    cfg=json.loads(Path(config_path).read_text(encoding='utf-8'))
    if (cfg['grid_seconds'],cfg['ma_windows'],cfg['median_window']) != (60,[3,5],3):
        raise ValueError('현재 구현은 60초 grid, MA3/5, median3 비교 전용입니다.')
    if (cfg['sequence_steps'],cfg['stride_steps'],cfg['minimum_coverage'],cfg['maximum_missing_run']) != (15,5,.8,1):
        raise ValueError('주 입력은 15개 시점·5개 이동·관측률 80%·연속 결측 최대 1개 비교안입니다. 길이별 수량은 별도 표를 확인하세요.')
    if cfg['session_gap_seconds'] != 180:
        raise ValueError('현재 관측 경과 시간 입력과 검사에는 180초 구간 기준을 사용합니다.')
    out=Path(output_dir)
    for folder in ['private','summary','figures']: (out/folder).mkdir(parents=True,exist_ok=True)
    source_paths=[Path(learning_dir)/f'{s}_{p}.parquet' for s in ['motion','gateway'] for p in SPLITS]
    original={str(p.resolve()):digest(p) for p in source_paths}
    signals, profiles=[],[]
    for sensor in ['motion','gateway']:
        frames=pd.concat([pd.read_parquet(Path(learning_dir)/f'{sensor}_{s}.parquet') for s in SPLITS],ignore_index=True)
        d,profile=regularize(frames,sensor,cfg);signals.append(d);profiles.append(profile)
    signals=pd.concat(signals,ignore_index=True)
    signals.to_parquet(out/'private/aligned_filtered_signals.parquet',index=False)
    pd.DataFrame(profiles).to_csv(out/'summary/sampling_profile.csv',index=False)
    comparison_metrics(signals).to_csv(out/'summary/filter_comparison.csv',index=False)
    cycle_diagnostics(signals,out).to_csv(out/'summary/cycle_diagnostics.csv',index=False)
    counts,packs=build_sequences(signals,cfg,out)
    counts.to_csv(out/'summary/sequence_counts.csv',index=False)
    plot_examples(signals,out)
    synthetic_benchmark(out,cfg['seed']).to_csv(out/'summary/synthetic_benchmark.csv',index=False)
    check={
        'input_files_unchanged':all(digest(p)==h for p,h in original.items()),
        'unique_session_channel_time':not signals.duplicated(['session_id','channel','timestamp']).any(),
        'one_patient_and_split_per_session':bool(signals.groupby('session_id')[['patient_id','split']].nunique().le(1).all().all()),
        'no_output_at_missing_raw':bool(signals.loc[signals.raw.isna(),['ma3','ma5','median3']].isna().all().all()),
        'all_arrays_finite_and_fixed_shape':all(np.isfinite(x).all() and x.shape[1:]==(cfg['sequence_steps'],len(FEATURES)) for x in packs.values()),
        'all_splits_have_windows':all(len(x)>0 for x in packs.values())}
    for sid,g in signals.loc[signals.sensor.eq('motion')].groupby('session_id'):
        if len(g)>1:assert g.timestamp.diff().dropna().dt.total_seconds().eq(60).all()
    check['regular_60_second_motion_grid']=True
    assert all(check.values()),check
    (out/'summary/validation.json').write_text(json.dumps({'status':'PASSED','checks':check,
        'python':platform.python_version(),'execution_environment':'python_cli_pipeline',
        'clinical_denoising_accuracy_verified':False,'model_trained':False},indent=2),encoding='utf-8')
    (out/'private/input_manifest.json').write_text(json.dumps(original,indent=2),encoding='utf-8')
    (out/'summary/applied_config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    print(counts.to_string(index=False)); print('Signal processing checks: PASSED')
    return counts


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--learning-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,default=Path('signal_results_private'))
    parser.add_argument('--config',type=Path,default=Path(__file__).with_name('signal_config.json'))
    args=parser.parse_args()
    run(args.learning_dir,args.output_dir,args.config)
