"""Review report items 1--3 using exports from the current raw-input run.

Called by run_review(preprocessed_dir, baseline_run_dir, dsp_run_dir, out_dir).
No dependency on earlier review folders or precomputed period results.
"""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from hr_risk.dsp import hampel_filter_1d

NAMES = ['sensor1','sensor2','sensor3','motion']
METHODS = ['clean_only','hampel','ma3','ma5','ma9']

def runs(mask):
    d=np.diff(np.r_[False,mask,False].astype(int))
    return zip(np.flatnonzero(d==1),np.flatnonzero(d==-1))

def apply_filter(s,method):
    y=np.full(s.shape,np.nan)
    for a,b in runs(np.isfinite(s)):
        v=s[a:b]
        if method=='clean_only': y[a:b]=v
        elif method=='hampel': y[a:b]=hampel_filter_1d(v,np.ones(len(v)),3,3.)
        else:
            w=int(method[2:]);r=w//2
            if len(v)>=w: y[a+r:b-r]=np.convolve(v,np.ones(w)/w,'valid')
    return y

def run_review(preprocessed_dir, baseline_run_dir, dsp_run_dir, out_dir):
    OUT=Path(out_dir)
    OUT.mkdir(parents=True,exist_ok=True)
    for d in ['01_raw_clean_dsp','02_filter_comparison','03_time_axis_and_period']:(OUT/d).mkdir(exist_ok=True)
    pre=Path(preprocessed_dir)
    clean_path=Path(baseline_run_dir)/'dataset_raw.npz'
    dsp_path=Path(dsp_run_dir)/'dataset_raw.npz'
    clean=np.load(clean_path); dsp=np.load(dsp_path)
    ids=clean['patient_ids'];assert np.array_equal(ids,dsp['patient_ids'])
    g=pd.read_csv(pre/'gateway_clean_body.csv',usecols=['patient_id','measured_at','sensor1_value','sensor2_value','sensor3_value','sensor1_clean','sensor2_clean','sensor3_clean'])
    m=pd.read_csv(pre/'motion_clean_body.csv',usecols=['patient_id','measured_at','motion_value','motion_clean','presence'])
    df=g.merge(m,on=['patient_id','measured_at'],validate='one_to_one').set_index(['patient_id','measured_at']).sort_index()
    df=df.loc[ids]
    assert np.array_equal(df.index.get_level_values(0),np.repeat(ids,180))
    vals=['sensor1_value','sensor2_value','sensor3_value','motion_value']
    cleans=['sensor1_clean','sensor2_clean','sensor3_clean','motion_clean']
    raw=df[vals].to_numpy().reshape(len(ids),180,4).transpose(0,2,1)
    c=df[cleans].to_numpy().reshape(len(ids),180,4).transpose(0,2,1)
    np.testing.assert_allclose(c,clean['multimodal_raw'][:,:4,:],rtol=1e-6,equal_nan=True)
    # Match the pipeline's float32 input representation before counting changes.
    c=clean['multimodal_raw'][:,:4,:].astype(float)
    after=dsp['multimodal_raw'][:,[0,2,1,3],:].astype(float)
    observed=dsp['multimodal_mask'][:,[0,2,1,3],:].astype(bool)
    presence=df['presence'].to_numpy().reshape(len(ids),180)
    present=presence==1
    change_counts=[]
    for j,name in enumerate(NAMES):
        r=raw[:,j];z=c[:,j];y=after[:,j]
        valid=np.isfinite(z)&present
        change_counts.append(dict(channel=name,total_points=r.size,raw_observed=int(np.isfinite(r).sum()),
            clean_observed=int(np.isfinite(z).sum()),quality_or_domain_excluded=int((np.isfinite(r)&~np.isfinite(z)).sum()),
            clean_excluded_by_presence=int((np.isfinite(z)&~present).sum()),
            dsp_observed_before_interpolation=int(observed[:,j].sum()),
            dsp_available=int(np.isfinite(y).sum()),interpolated=int((np.isfinite(y)&~observed[:,j]).sum()),
            observed_value_changed=int((valid&np.isfinite(y)&~np.isclose(z,y,atol=1e-5,rtol=0,equal_nan=True)).sum())))
    pd.DataFrame(change_counts).to_csv(OUT/'01_raw_clean_dsp/stage_counts.csv',index=False,encoding='utf-8-sig')
    # Pick one patient for every channel: maximum HR exclusions, then interpolations.
    excluded=(np.isfinite(raw[:,0])&~np.isfinite(c[:,0])).sum(axis=1)
    filled=(np.isfinite(after[:,0])&~observed[:,0]).sum(axis=1)
    idx=int(np.lexsort((np.arange(len(ids))*-1,filled,excluded))[-1])
    t=np.arange(180)
    for j,name in enumerate(NAMES):
        fig,axes=plt.subplots(3,2,figsize=(14,9),sharex=True)
        finite=c[idx,j,np.isfinite(c[idx,j])]
        lo,hi=np.quantile(finite,[.01,.99]) if len(finite) else (0,1)
        pad=max((hi-lo)*.15,.01);lo-=pad;hi+=pad
        allv=np.r_[raw[idx,j],c[idx,j],after[idx,j]];allv=allv[np.isfinite(allv)]
        ymin,ymax=allv.min(),allv.max();p=max((ymax-ymin)*.08,.01)
        dsp_label='After DSP: presence + '+('Hampel + ' if j<3 else '')+'bounded PCHIP'
        for row,(v,label,col) in enumerate([(raw[idx,j],'Raw numeric measurements','#777777'),(c[idx,j],'After quality/domain cleaning','#1665a0'),(after[idx,j],dsp_label,'#15845a')]):
            for colidx,ax in enumerate(axes[row]):
                ax.plot(t,v,'.-',lw=.7,ms=3,color=col)
                for a,b in runs(~present[idx]): ax.axvspan(a-.5,b-.5,color='gray',alpha=.13)
                if row==0:
                    rem=np.isfinite(v)&~np.isfinite(c[idx,j]);ax.scatter(t[rem],v[rem],marker='x',color='#c0392b',s=35,label='Excluded in cleaning')
                if row==2:
                    fill=np.isfinite(v)&~observed[idx,j];ax.scatter(t[fill],v[fill],color='#e69f00',s=30,label='Interpolated',zorder=4)
                    changed=observed[idx,j]&np.isfinite(c[idx,j])&~np.isclose(c[idx,j],v,atol=1e-5,rtol=0,equal_nan=True)
                    ax.scatter(t[changed],v[changed],facecolors='none',edgecolors='purple',s=35,label='Observed value replaced')
                ax.set_ylim((ymin-p,ymax+p) if colidx==0 else (lo,hi))
                ax.set_title(label+(' | full range' if colidx==0 else ' | zoom (extremes may be clipped)'),fontsize=9)
                ax.set_ylabel(name+' (source units)');ax.grid(alpha=.2)
                if row in [0,2]:ax.legend(fontsize=7,loc='upper right')
        for ax in axes[-1]:ax.set_xlabel('Minutes from first sample (0-179)')
        fig.suptitle(f'{name}: same example patient #{idx+1}; gray shading = absent/unknown',fontsize=12)
        fig.tight_layout();fig.savefig(OUT/f'01_raw_clean_dsp/{name}_stages.png',dpi=150);plt.close(fig)
    export=pd.DataFrame({'minute':t,'presence':presence[idx]})
    for j,name in enumerate(NAMES):
        export[name+'_raw']=raw[idx,j];export[name+'_clean']=c[idx,j];export[name+'_dsp']=after[idx,j]
        export[name+'_observed_mask']=observed[idx,j].astype(int)
    export.to_csv(OUT/'01_raw_clean_dsp/example_values.csv',index=False,encoding='utf-8-sig')

    # Isolate FILTER effect: same cleaned, presence-gated input, no interpolation.
    x=np.where(present[:,None,:],c,np.nan)
    outputs={method:np.array([[apply_filter(s,method) for s in patient] for patient in x]) for method in METHODS}
    common=np.logical_and.reduce([np.isfinite(y) for y in outputs.values()])
    metrics=[];patient_metrics=[]
    for j,name in enumerate(NAMES):
        v=x[:,j];mask=common[:,j];pairs=mask[:,1:]&mask[:,:-1]
        orig_diff=np.diff(v,axis=1);diff_abs=np.abs(orig_diff[pairs])
        threshold=float(np.quantile(diff_abs,.9)) if len(diff_abs) else np.nan
        sharp=pairs&(np.abs(orig_diff)>=threshold)&(np.abs(orig_diff)>1e-8)
        for method,yall in outputs.items():
            y=yall[:,j];delta=(y-v)[mask];dy=np.diff(y,axis=1)
            slope_ratios=np.abs(dy[sharp])/np.abs(orig_diff[sharp])
            row=dict(channel=name,method=method,input_available=int(np.isfinite(v).sum()),
                     output_available=int(np.isfinite(y).sum()),common_points=int(mask.sum()),common_adjacent_pairs=int(pairs.sum()),
                     changed_points=int((np.abs(delta)>1e-5).sum()),mae_vs_clean=float(np.mean(np.abs(delta))),
                     rmse_vs_clean=float(np.sqrt(np.mean(delta**2))),diff_rms=float(np.sqrt(np.mean(dy[pairs]**2))),
                     sharp_input_threshold=threshold,sharp_pairs=int(sharp.sum()),
                     sharp_diff_median_ratio=float(np.median(slope_ratios)) if len(slope_ratios) else np.nan)
            peaks=[];ptps=[];peak_shifts=[]
            for i in range(len(ids)):
                ok=mask[i]
                if ok.sum()<2:continue
                a=v[i,ok];b=y[i,ok];indices=np.flatnonzero(ok)
                pdiff=float(b.max()-a.max());prange=float(np.ptp(b)-np.ptp(a))
                shift=int(indices[np.argmax(b)]-indices[np.argmax(a)])
                peaks.append(pdiff);ptps.append(prange);peak_shifts.append(abs(shift))
                patient_metrics.append(dict(patient_id=str(ids[i]),channel=name,method=method,common_points=int(ok.sum()),
                                            peak_value_change=pdiff,range_change=prange,
                                            max_location_shift_minutes=shift,
                                            mae_vs_clean=float(np.mean(np.abs(b-a)))))
            row.update(patients_with_common_points=len(peaks),median_peak_value_change=float(np.median(peaks)),
                       median_range_change=float(np.median(ptps)),median_abs_max_location_shift=float(np.median(peak_shifts)))
            metrics.append(row)
    metrics=pd.DataFrame(metrics)
    metrics.to_csv(OUT/'02_filter_comparison/metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(patient_metrics).to_csv(OUT/'02_filter_comparison/patient_metrics.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(OUT/'02_filter_comparison/filtered_signals.npz',patient_ids=ids,channel_names=NAMES,common_mask=common,**outputs)
    fig,axes=plt.subplots(4,2,figsize=(14,12))
    colors=['#888888','#9b59b6','#1769aa','#d95f02','#279457']
    fi=int(np.argmax(common.sum(axis=(1,2))))
    # Full session plus most common support in a 40-sample window (same example).
    for j,name in enumerate(NAMES):
        counts=np.convolve(common[fi,j].astype(int),np.ones(40),'valid');start=int(np.argmax(counts))
        for k,ax in enumerate(axes[j]):
            for method,col in zip(METHODS,colors):ax.plot(t,outputs[method][fi,j],'.-',lw=.9,ms=2,color=col,label=method)
            if k==1:ax.set_xlim(start,start+39)
            ax.set_title(name+(' | full session' if k==0 else ' | 40-minute zoom'));ax.set_ylabel('Source units');ax.grid(alpha=.2)
            if j==0:ax.legend(fontsize=7,ncol=2)
    for ax in axes[-1]:ax.set_xlabel('Minutes from first sample')
    fig.suptitle(f'Filter-only comparison: example #{fi+1}; identical cleaned input; no interpolation; presence-gated')
    fig.tight_layout();fig.savefig(OUT/'02_filter_comparison/filter_comparison.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for method in METHODS[1:]:
        a=metrics[metrics.method==method];base=metrics[metrics.method=='clean_only']
        axes[0].plot(NAMES,a.diff_rms.to_numpy()/base.diff_rms.to_numpy(),'o-',label=method)
        axes[1].plot(NAMES,a.sharp_diff_median_ratio,'o-',label=method)
    axes[0].set_title('Adjacent-difference RMS / cleaned input')
    axes[1].set_title('Median retained magnitude of sharp input differences')
    for ax in axes:ax.axhline(1,color='gray',ls='--');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'02_filter_comparison/metric_comparison.png',dpi=150);plt.close(fig)

    times=pd.to_datetime(df.index.get_level_values(1));steps=[];time_rows=[]
    for i,pid in enumerate(ids):
        ts=times[i*180:(i+1)*180];ds=np.asarray((ts[1:]-ts[:-1]).total_seconds());steps.extend(ds)
        time_rows.append(dict(patient_id=str(pid),samples=len(ts),span_seconds=(ts[-1]-ts[0]).total_seconds(),
                              all_intervals_60s=bool(np.all(ds==60)),duplicate_timestamps=int(ts.duplicated().sum())))
    pd.DataFrame(time_rows).to_csv(OUT/'03_time_axis_and_period/time_axis_audit.csv',index=False,encoding='utf-8-sig')
    reference=analyze_periods(after, ids, OUT/'03_time_axis_and_period')
    manifest=dict(patients=len(ids),channels=NAMES,samples=180,first_to_last_minutes=179,
                  all_intervals_60s=bool(np.all(np.array(steps)==60)),total_adjacent_intervals=len(steps),
                  example_patient_index=idx,example_selection='maximum HR cleaning exclusions; then maximum HR interpolations; then first index',
                  filter_example_patient_index=fi,filter_example_selection='most common finite output points summed over four channels; first tie',
                  raw_definition='Parsed numeric original body measurements; excludes corrupt/unparseable rows and duplicated appended tail; missing values remain NaN.',
                  source_paths=[str(clean_path),str(dsp_path),str(pre)],
                  filter_policy='same cleaned presence-gated input; contiguous finite runs; no interpolation; full MA windows; common finite locations for all five methods; adjacent pairs also common',
                  stable_period_candidates=reference['stable_patient_channel_segments'])
    # Check unchanged baseline, no gap filling, and no use of absent values.
    np.testing.assert_allclose(outputs['clean_only'],x,equal_nan=True)
    for y in outputs.values():assert np.isnan(y[~np.isfinite(x)]).all()
    probe=np.array([1.,2.,3.,np.nan,10.,20.,30.])
    np.testing.assert_allclose(apply_filter(probe,'ma3'),[np.nan,2,np.nan,np.nan,np.nan,20,np.nan],equal_nan=True)
    assert manifest['all_intervals_60s'] and x.shape==(len(ids),4,180)
    manifest['checks_passed']=['clean input matches saved 14-channel array','patient order matches DSP','filter gap boundaries','no added observations',f'all {len(steps)} time intervals are 60 seconds']
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(metrics[['channel','method','common_points','mae_vs_clean','diff_rms','sharp_diff_median_ratio','median_peak_value_change']].to_string(index=False))
    write_results(OUT,manifest,metrics,change_counts)
    return manifest




def acf(x, maxlag):
    # Fixed-mean, fixed-energy ACF on ONE contiguous, linearly detrended run.
    t = np.arange(len(x))
    z = x-np.polyval(np.polyfit(t, x, 1), t)
    energy = z@z
    if energy < 1e-10:
        return np.full(maxlag+1, np.nan)
    return np.array([z[:len(z)-k]@z[k:]/energy for k in range(maxlag+1)])

def candidate(x, window):
    y = np.convolve(x, np.ones(window)/window, 'valid')
    limit = min(30, len(y)//3)
    low = max(6, 2*window)
    if limit < low:
        return None
    a = acf(y, 2*limit+1)
    peaks, _ = find_peaks(a)
    peaks = [p for p in peaks if low <= p <= limit and a[p] >= .4 and a[2*p] >= .2]
    if not peaks:
        return None
    p = max(peaks, key=lambda p: a[p]+a[2*p])
    raw = acf(x, 2*p)
    return dict(period_minutes=int(p), acf_period=float(a[p]), acf_twice=float(a[2*p]),
                raw_acf_period=float(raw[p]), raw_acf_twice=float(raw[2*p]))


def analyze_periods(x, ids, destination):
    """Recompute recurrence candidates from THIS run; no prior result reuse."""
    destination = Path(destination)
    windows = (3, 5, 9)
    rows = []
    segments = []
    for i in range(len(x)):
        for c, name in enumerate(NAMES):
            for a, b in runs(np.isfinite(x[i,c])):
                segments.append(dict(patient_id=str(ids[i]), channel=name, start=int(a), stop=int(b), length=int(b-a)))
                for w in windows:
                    if b-a-w+1 < 3*max(6, 2*w):
                        continue
                    result = candidate(x[i,c,a:b], w)
                    rows.append(dict(patient_id=str(ids[i]), patient_index=i, channel=name, channel_index=c,
                                     start=int(a), stop=int(b), length=int(b-a), window=w,
                                     candidate=result is not None, **(result or {})))
    cols = ['patient_id','patient_index','channel','channel_index','start','stop','length','window',
            'candidate','period_minutes','acf_period','acf_twice','raw_acf_period','raw_acf_twice']
    result = pd.DataFrame(rows, columns=cols)
    result['stable_3_and_5'] = False
    for _, group in result.groupby(['patient_id','channel','start','stop']):
        a=group[(group.window==3)&group.candidate]
        b=group[(group.window==5)&group.candidate]
        if len(a) and len(b) and abs(a.iloc[0].period_minutes-b.iloc[0].period_minutes)<=2:
            if min(a.iloc[0].raw_acf_period,b.iloc[0].raw_acf_period)>=.2:
                result.loc[group.index[group.window.isin([3,5])], 'stable_3_and_5']=True
    result.to_csv(destination/'period_candidates.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(segments,columns=['patient_id','channel','start','stop','length']).to_csv(
        destination/'contiguous_segments.csv',index=False,encoding='utf-8-sig')
    summary=[]
    for name in NAMES:
        for w in windows:
            sub=result[(result.channel==name)&(result.window==w)]
            summary.append(dict(channel=name,window_minutes=w,eligible_segments=len(sub),
                                candidate_segments=int(sub.candidate.sum()),stable_segments=int(sub.stable_3_and_5.sum()),
                                eligible_patients=int(sub.patient_id.nunique())))
    pd.DataFrame(summary).to_csv(destination/'summary.csv',index=False,encoding='utf-8-sig')
    details=dict(stable_patient_channel_segments=int(result[result.stable_3_and_5].groupby(['patient_id','channel','start']).ngroups),
                 summary=summary, recomputed=True,
                 input='This execution: DSP conditioned, before z-score; known-present finite runs only.',
                 policy='Centered full-window MA3/5/9; run-wise linear detrending; P=6..30 min and P>=2*window; >=3 cycles; local ACF(P)>=0.4 and ACF(2P)>=0.2; MA3/MA5 difference <=2 min plus input ACF(P)>=0.2.',
                 limitations='Exploratory thresholds, no significance test; smoothing/interpolation effects remain; cross-window stability is restricted to >=10-minute candidates.')
    (destination/'analysis.json').write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding='utf-8')
    # Show a documented example for each channel; never concatenate across gaps.
    fig, axes=plt.subplots(4,2,figsize=(14,12))
    for c,name in enumerate(NAMES):
        sub=result[(result.channel==name)&(result.window==3)].sort_values(['stable_3_and_5','candidate','length'],ascending=False)
        if sub.empty:
            for ax in axes[c]: ax.text(.5,.5,'No run long enough for candidate search',ha='center',transform=ax.transAxes)
            continue
        row=sub.iloc[0];i=int(row.patient_index);a=int(row.start);b=int(row.stop)
        source=x[i,c];t=np.arange(len(source));ax=axes[c,0]
        ax.plot(t,source,'.-',color='gray',lw=.6,label='DSP input')
        for w,color in zip(windows,['#1769aa','#d95f02','#279457']):
            ax.plot(t,apply_filter(source,'ma'+str(w)),color=color,label=f'MA {w}')
        ax.axvspan(a,b-1,color='blue',alpha=.08)
        ax.set_title(f'{name}: selected recurrence example #{i+1}');ax.set_xlabel('Minutes from first sample')
        if c==0:ax.legend(fontsize=7)
        v=source[a:b];lag=min(30,len(v)//2);ax=axes[c,1]
        ax.plot(np.arange(lag+1),acf(v,lag),color='gray',label='Input')
        for w,color in zip(windows,['#1769aa','#d95f02','#279457']):
            if len(v)-w+1>lag:ax.plot(np.arange(lag+1),acf(np.convolve(v,np.ones(w)/w,'valid'),lag),color=color,label=f'MA {w}')
        ax.axhline(0,color='black',lw=.5);ax.set(title=f'Run-wise detrended ACF ({b-a} samples)',xlabel='Lag (minutes)',ylim=(-1,1))
        if c==0:ax.legend(fontsize=7)
    for ax in axes.flat:ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(destination/'ma_period_exploration.png',dpi=150);plt.close(fig)
    wave=np.sin(2*np.pi*np.arange(180)/12)
    assert candidate(wave,3)['period_minutes']==12 and candidate(wave,5)['period_minutes']==12
    return details

def write_results(destination, manifest, metrics, change_counts):
    destination=Path(destination)
    period_dir=destination/'03_time_axis_and_period'
    n=manifest['patients'];stable=manifest['stable_period_candidates']
    lines=['# 신호처리 보완 1~3번 결과','',
        f'현재 실행에서 {n}명 × 180시점, 센서값 3개와 움직임을 분석했다. 모델 학습은 수행하지 않았다.', '',
        '## 1. 원본 → 정제 → DSP','',
        '원본은 원천 body를 파싱한 측정값으로 결측·스파이크를 유지했다. 파손 행과 덧붙인 중복 tail은 신호에 재포함하지 않았다.',
        '동일 환자·구간의 3단 그래프와 확대 그림, 제외·보간·관측값 교체 표식을 제공한다. 센서2/3의 의미와 단위는 미확정이다.', '',
        '## 2. 필터별 변화 비교','',
        '정제만 / Hampel / MA3 / MA5 / MA9를 동일한 정제·재실 입력에 보간 없이 각각 적용했다. 모든 방법에 공통으로 값이 있는 시점에서 지표를 계산했다.', '',
        '| 채널 | 방법 | 공통 시점 | 인접 차분 RMS / 정제 | 큰 차분 크기 보존 중앙값 |',
        '|---|---|---:|---:|---:|']
    for _,r in metrics.iterrows():
        baseline=metrics[(metrics.channel==r.channel)&(metrics.method=='clean_only')].iloc[0]
        ratio=r.diff_rms/baseline.diff_rms if baseline.diff_rms>0 else float('nan')
        lines.append(f'| {r.channel} | {r.method} | {r.common_points} | {ratio:.3f} | {r.sharp_diff_median_ratio:.3f} |')
    lines += ['',
        '큰 차분은 공통 인접쌍에서 입력 절대 차분의 90백분위 이상이며 0이 아닌 값이다. 비율은 동일 인접쌍의 처리 후/전 크기의 중앙값이다. 참 사건 유지율이 아니다.',
        '이동평균은 변동과 피크·급변을 함께 약화시킬 수 있다. 깨끗한 참 신호가 없으므로 이 표를 잡음 제거 정확도나 최적 필터의 증거로 해석하지 않는다.',
        '공통 평가 구간은 MA9가 가능한 긴 구간에 한정되어 대표성이 제한된다. 출력 가능 시점 수, MAE/RMSE, 변경 수, 피크 값·범위·최댓값 위치 변화는 metrics.csv와 patient_metrics.csv에 제공한다.',
        '최댓값 위치 변화는 여러 피크 중 최대가 바뀐 결과일 수 있으며 필터 지연 자체가 아니다.', '',
        '## 3. 샘플링 간격·시간축·길이·반복 주기','',
        f"환자별 인접 시각 {manifest['total_adjacent_intervals']:,}개가 모두 60초 간격인지 확인한 결과: {manifest['all_intervals_60s']}.",
        'gateway와 motion은 환자 ID·측정 시각 기준 1:1로 정렬했다. 각 세션은 180시점이며 첫·마지막 시각 차이는 179분이다.',
        '이 cohort는 이미 동일한 60초 간격이므로 추가 리샘플링이 필요하지 않다. 시간 행이 완전한 것과 값 결측이 없는 것은 다르다.',
        '길이는 완전한 180시점 세션 선택으로 맞췄다. 불완전 세션을 늘리거나 긴 파형을 압축하지 않았다. 새 데이터가 다른 간격이면 정책 재검토가 필요하다.',
        f'이번 실행의 DSP 값에 MA·자기상관 탐색을 다시 수행했다. 탐색 기준에서 MA3/MA5 안정성 조건을 통과한 구간: {stable}개.',
        '안정 후보가 없다는 결과는 주기가 없다는 증명이 아니다. 수집 간격을 통일하는 일과 반복 주기를 발견하는 일은 다르다.',
        '탐색 범위는 6~30분, 창의 2배 이상, 평활화 후 최소 3주기이며, ACF(P)≥0.4와 ACF(2P)≥0.2의 국소 봉우리를 요구했다. MA3/MA5 ±2분 일치와 입력 ACF(P)≥0.2를 안정성 기준으로 삼았다. 창별 최소 간격 때문에 창 간 안정성 비교는 10분 이상 후보에 한정된다.',
        '이 기준은 임의 탐색 기준이며 통계적 유의성 검정은 아니다. 분석 구간은 짧고 평활화·보간에 의한 상관이 남을 수 있다.', '',
        '## 범위와 재현','',
        '원본 5개 파일부터 표준 테이블·14/16채널 입력 생성·추가 검토까지 노트북 하나로 실행한다. 기존 로컬 분석 결과를 읽거나 숫자를 복사하지 않는다.',
        '중심 창 필터·PCHIP는 미래 관측을 사용할 수 있는 오프라인 처리다. 논문 조사, 실시간 설계, 모델 학습·교차검증은 이번 범위에서 제외한다.',
        '원본·필터 예시 선택 규칙과 입력 경로는 manifest.json, 단계별 전체 수치는 stage_counts.csv에 기록했다.']
    text='\n'.join(lines)+'\n'
    (destination/'RESULTS.md').write_text(text,encoding='utf-8')
    (period_dir/'interpretation.md').write_text('\n'.join(lines[lines.index('## 3. 샘플링 간격·시간축·길이·반복 주기'):]),encoding='utf-8')
