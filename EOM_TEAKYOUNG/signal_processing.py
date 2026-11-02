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
from matplotlib import font_manager
from scipy.signal import welch, lombscargle

SPLITS = ['train', 'validation', 'test']
METHODS = ['raw', 'ma3', 'ma5', 'median3']
FEATURES = ['raw_scaled', 'ma3_scaled', 'raw_missing', 'ma3_missing',
            'age_since_observation_scaled', 'history_available']


def configure_plot_style():
    """Windows와 Colab의 한글 글꼴을 등록한다. 글꼴 파일은 공유본에 복사하지 않는다."""
    for path in [Path('C:/Windows/Fonts/malgun.ttf'),
                 Path('/usr/share/fonts/truetype/nanum/NanumGothic.ttf')]:
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            family=font_manager.FontProperties(fname=str(path)).get_name()
            break
    else:
        available={f.name for f in font_manager.fontManager.ttflist}
        family=next((n for n in ['Malgun Gothic','NanumGothic','Noto Sans CJK KR','AppleGothic'] if n in available),None)
        if family is None:
            raise RuntimeError('한글 글꼴이 필요합니다. Colab은 첫 설치 셀에서 fonts-nanum을 설치하세요.')
    plt.rcParams.update({'font.family':family,'axes.unicode_minus':False,'font.size':12,
                         'axes.titlesize':14,'axes.labelsize':12,'legend.fontsize':10,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'figure.facecolor':'white','axes.facecolor':'white'})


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
    configure_plot_style()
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
            axes[0].plot(periods, power[valid]); axes[0].set(xlabel='반복 주기 후보 (분)', ylabel='파워 스펙트럼 밀도', title='학습 자료의 최장 연속 관측 구간')
            axes[1].plot(np.arange(1, len(acf)+1), acf); axes[1].set(xlabel='시간 간격 (분)', ylabel='자기상관', title='반복성 탐색 · 주기 확정 아님')
            fig.suptitle(f'{sensor} / {channel} · 단위 표기별 탐색 결과')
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
                ax.plot(periods,power); ax.set(xlabel='반복 주기 후보 (분)',ylabel='정규화된 Lomb–Scargle 파워',
                    title='실제 관측 시각으로 반복성 탐색 · 확정된 주기 아님')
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
    configure_plot_style()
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
            # 한 그림에서 읽을 양을 줄인다. 필터는 전체 구간에서 계산된 저장값을 그대로 쓴다.
            a = max(0, min(pos-10, len(chosen)-30))
            g = chosen.iloc[a:a+30].reset_index(drop=True)
            x = (g.timestamp-g.timestamp.iloc[0]).dt.total_seconds()/60
            fig, axes = plt.subplots(3, 2, figsize=(14, 10.2), sharex=True, sharey=True)
            methods=[('ma3','3개 관측 이동평균 (MA3)','#d66b13'),
                     ('ma5','5개 관측 이동평균 (MA5)','#16816c'),
                     ('median3','3개 관측 이동 중앙값','#7752a2')]
            for row,(method,label,color) in enumerate(methods):
                left,right=axes[row]
                left.plot(x,g.raw,'o-',color='#2166a5',ms=4.5,lw=1.8,label='원래 관측값',zorder=3)
                right.plot(x,g.raw,'o--',color='#9ba7b4',alpha=.65,ms=3,lw=1,label='원래 값 · 비교 기준',zorder=2)
                right.plot(x,g[method],'o-',color=color,ms=5,lw=2.6,label=label,zorder=4)
                count=int(g[method].notna().sum())
                left.set_title(f'처리 전 · 원래 관측값',loc='left',pad=12)
                right.set_title(f'처리 후 · {label}  |  계산 {count}/{len(g)}개',loc='left',pad=12)
                if count==0:
                    right.text(.5,.54,'연속 관측 부족으로 계산값 없음',transform=right.transAxes,
                               ha='center',va='center',fontsize=12,color='#77502b',
                               bbox=dict(facecolor='white',edgecolor='#d9dfe6',alpha=.95,pad=8))
                for ax in [left,right]:
                    for t in x[g.raw.isna()]:ax.axvspan(t-.4,t+.4,color='#e6b7ba',alpha=.32,zorder=0)
                    ax.grid(axis='y',color='#dfe5ec',lw=.8)
                    ax.set_axisbelow(True);ax.tick_params(labelbottom=True)
                    ax.set_xlim(float(x.min())-.35,float(x.max())+.35)
                    ax.legend(loc='upper right',framealpha=.94,edgecolor='#e3e8ee')
                left.set_ylabel('관측값')
            for ax in axes[-1]:ax.set_xlabel('표시 구간 시작 후 경과 시간 (분)')
            case_label='급격한 변화가 있는 사례' if case=='change' else '결측이 있는 사례'
            fig.suptitle(f'{sensor} · {channel}  |  신호처리 전후 비교',fontsize=19,fontweight='bold',y=.985)
            fig.text(.5,.947,f'{case_label} · 최대 30개 시점 확대 · 모든 그림의 시간축과 세로축 동일',ha='center',fontsize=12,color='#475569')
            fig.text(.06,.032,'붉은 배경: 원래 관측값 없음  |  선이 끊긴 곳: 결측 또는 필터 계산 불가',fontsize=11,color='#475569')
            fig.text(.06,.009,'현재와 과거만 사용 · 측정 단위 미확정 · 부드러운 정도가 실제 노이즈 제거 정확도를 뜻하지 않음',fontsize=10,color='#64748b')
            fig.subplots_adjust(top=.89,bottom=.10,left=.075,right=.985,hspace=.46,wspace=.12)
            name=f'before_after_{sensor}_{channel}_{case}.png'
            fig.savefig(out/'figures'/name,dpi=165); plt.close(fig)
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
    configure_plot_style()
    fig, axes = plt.subplots(2,2,figsize=(13,7.5),sharey=True)
    colors={'ma3':'#d66b13','ma5':'#16816c','median3':'#7752a2'}
    labels={'ma3':'이동평균 MA3','ma5':'이동평균 MA5','median3':'이동 중앙값'}
    for row,(start,stop,title) in enumerate([(0,360,'전체 흐름'),(140,190,'급변 구간 확대')]):
        use=(t>=start)&(t<stop)
        axes[row,0].plot(t[use],noisy[use],lw=1,color='#2166a5',label='노이즈를 더한 값')
        axes[row,0].plot(t[use],truth[use],'k--',lw=1.8,label='알고 있는 정답')
        for m in ['ma3','ma5','median3']:axes[row,1].plot(t[use],d.loc[use,m],lw=1.6,label=labels[m],color=colors[m])
        axes[row,1].plot(t[use],truth[use],'k--',lw=1.8,label='알고 있는 정답')
        axes[row,0].set_title(f'처리 전 · {title}',loc='left');axes[row,1].set_title(f'처리 후 · {title}',loc='left')
        for ax in axes[row]:ax.set_xlabel('가상 시간 (분)');ax.set_ylabel('신호값');ax.legend(fontsize=9);ax.grid(axis='y',alpha=.2)
    fig.suptitle('가상 신호 비교 · 급격한 변화가 약해지거나 늦어지는지 확인',fontsize=17,fontweight='bold')
    fig.text(.5,.015,'정답을 알고 만든 보조 실험이며 실제 환자 측정값이 아닙니다.',ha='center',color='#64748b',fontsize=11)
    fig.tight_layout(rect=(0,.04,1,.94))
    fig.savefig(out/'figures/synthetic_before_after.png',dpi=165); plt.close(fig)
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
