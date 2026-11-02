"""실제 실행 집계로 초보자용 설명·그래프와 notebook 실행 자료를 정리한다."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from signal_processing import configure_plot_style


def write_report(result_dir, doc_dir):
    configure_plot_style()
    result_dir,doc_dir=Path(result_dir),Path(doc_dir)
    doc_dir.mkdir(parents=True,exist_ok=True)
    summary=result_dir/'summary'
    counts=pd.read_csv(summary/'sequence_counts.csv')
    filters=pd.read_csv(summary/'filter_comparison.csv',keep_default_na=False)
    sampling=pd.read_csv(summary/'sampling_profile.csv')
    cycles=pd.read_csv(summary/'cycle_diagnostics.csv',keep_default_na=False)
    signals=pd.read_parquet(result_dir/'private/aligned_filtered_signals.parquet')
    motion=signals.loc[signals.sensor.eq('motion')]
    availability=signals.groupby(['sensor','channel']).agg(grid_points=('raw','size'),observed_points=('raw','count'),
        inserted_empty_slots=('record_count',lambda x:int(x.eq(0).sum())),ma3_points=('ma3','count'),ma5_points=('ma5','count'))
    availability.to_csv(summary/'signal_availability.csv')
    # 길이 선택으로 얼마나 남는지 비교한다. 추가 학습이나 test 기반 선택은 하지 않는다.
    sensitivity=[]
    for split in ['train','validation','test']:
        part=motion.loc[motion.split.eq(split)]
        groups=[g for _,g in part.groupby('session_id',sort=False)]
        for length in [5,15,30]:
            candidate=accepted=strict=0
            for g in groups:
                raw=g.raw.to_numpy(float)
                for end in range(length-1,len(g),5):
                    candidate+=1
                    mask=~np.isfinite(raw[end-length+1:end+1])
                    consecutive=bool((mask[1:] & mask[:-1]).any())
                    accepted+=int(mask.mean()<=.2 and not consecutive)
                    strict+=int(not mask.any())
            sensitivity.append(dict(split=split,steps=length,candidate_windows=candidate,
                                    accepted_80pct_no_consecutive_missing=accepted,fully_observed_raw_windows=strict))
    pd.DataFrame(sensitivity).to_csv(summary/'length_comparison.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    counts.set_index('split')[['candidate_windows','accepted_windows','fully_observed_raw_and_ma3_windows']].plot.bar(ax=axes[0],rot=0)
    axes[0].set(title='품질 기준을 적용하면 입력이 얼마나 남나?',ylabel='입력 구간 수',xlabel='데이터 분할')
    axes[0].set_xticklabels(['학습\n(train)','검증\n(validation)','평가\n(test)'])
    axes[0].legend(['전체 후보','결측 표시와 함께 채택','원래 값·MA3 모두 완전'],fontsize=9)
    axes[0].set_ylim(0,counts.candidate_windows.max()*1.25)
    for bars in axes[0].containers:axes[0].bar_label(bars,labels=[f'{b.get_height():,.0f}' for b in bars],padding=3,fontsize=9)
    a=filters.loc[filters.sensor.eq('motion') & filters.split.eq('train')].copy()
    axes[1].bar(a.method,pd.to_numeric(a.mean_absolute_change),color=['#4676a9','#e48832','#52a47d','#9867b2'])
    axes[1].set(title='처리 후 짧은 변동이 얼마나 줄었나?',ylabel='인접 관측값의 평균 절대 변화량',xlabel='처리 방법')
    axes[1].set_xticks(range(4),['원래 값','MA3','MA5','이동 중앙값'])
    for bars in axes[1].containers:axes[1].bar_label(bars,fmt='%.3f',padding=4,fontsize=11)
    axes[1].set_ylim(0,pd.to_numeric(a.mean_absolute_change).max()*1.2)
    for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.text(.5,.02,'오른쪽: 학습 자료의 같은 관측 쌍에서 비교 · 변화량 감소가 실제 노이즈 제거 정확도를 뜻하지는 않음',ha='center',fontsize=10,color='#64748b')
    fig.tight_layout(rect=(0,.06,1,1));fig.savefig(result_dir/'figures/input_and_smoothing_summary.png',dpi=165);plt.close(fig)
    row=[]
    for r in counts.itertuples():
        row.append(f'|{r.split}|{r.candidate_windows:,}|{r.excluded_low_coverage:,}|{r.excluded_consecutive_missing:,}|{r.accepted_windows:,}|{r.fully_observed_raw_and_ma3_windows:,}|')
    raw_n=len(motion);obs_n=int(motion.raw.notna().sum());inserted=int(motion.record_count.eq(0).sum())
    available_ma=int(motion.ma3.notna().sum())
    ma3=a.loc[a.method.eq('ma3')].iloc[0];ma5=a.loc[a.method.eq('ma5')].iloc[0];raw=a.loc[a.method.eq('raw')].iloc[0]
    lomb=cycles.loc[cycles.sensor.eq('motion')].iloc[0]
    cycle_text=(f"결측을 채우지 않은 실제 관측 시각의 Lomb–Scargle 보조 분석에서 약 {float(lomb.dominant_period_minutes):.2f}분의 최대 스펙트럼 후보가 나왔습니다. 한 구간의 탐색 결과이며 안정된 반복 주기나 생리학적 주기로 확정하지 않았습니다."
                if 'lomb_scargle' in str(lomb.status) else '충분히 긴 완전 관측 구간이 부족하여 반복 주기를 확정하지 않았습니다.')
    text=f'''# 엄태경 — 시계열 신호처리 실행 결과

실행일: 2026-11-02. 기존 원본 5개를 다시 읽어 정제·시간순 분리까지 실행한 뒤 신호처리를 추가했습니다. 기존 기본 전처리 결과는 그대로 두고 새 결과를 별도 폴더에 저장했습니다. 이 보고서는 Python 실행 집계를 설명합니다. notebook의 실제 Google Colab 전체 실행 여부는 별도의 실행 확인 기록을 따릅니다.

## 이번에 추가한 내용

|작업|실제로 수행한 내용|
|---|---|
|시간축|환자·split별 60초 간격 정렬, 빈 시간 칸 추가|
|신호처리|현재 포함 과거 MA3·MA5·median3 비교|
|실시간 조건|미래 값을 쓰지 않고 결측을 가로질러 평균내지 않음|
|그림|같은 구간·같은 축에서 처리 전후를 나란히 출력|
|길이|15개 시점으로 묶고 5개 시점씩 이동, 5/15/30 길이도 수량 비교|
|입력|관측값·MA3·결측 표시·관측 경과 시간 등 6개 특징|
|scaling|train 중앙값과 IQR만 사용, 큰 값 절삭 없음|
|검증|원본 보존·고정 길이·유한한 배열·구간 분리 및 미래 참조 검사|

## 1. 기존 정제 결과에서 출발했습니다

원본의 값과 0은 유지했습니다. 모호한 날짜, 같은 선택 값의 반복, 값 충돌은 기존 기준으로 처리했습니다. 최종 motion 149,933행과 gateway 148,879행은 이전 실행과 같았습니다. 기존 60/20/20의 고유 시각 기준 분리를 유지하고 각 split 안에서만 필터와 입력 구간을 만들었습니다. 따라서 MA가 다른 split의 관측을 가져오지 않습니다.

## 2. 시간축을 맞춘 이유

두 자료 모두 같은 환자·장비 범위에서 양의 기록 간격 중앙값은 60초였습니다. 이번 대상에는 분 경계에서 벗어난 시각이 없었습니다. 그래서 60초 시간 칸을 사용했습니다. 이것은 확인된 센서 내부 sampling 주기가 아니라 현재 파일의 기록 간격입니다.

시간 칸은 (t-60초,t]이며 끝 시각 t로 표시합니다. 여러 값이 한 칸에 들어오면 중앙값을 쓰도록 구현했지만 이번 입력은 분 경계에 있어 시간 반올림으로 값이 합쳐지지 않았습니다. 데이터의 진짜 반복 속도를 늘리거나 줄이지 않았습니다. 값의 크기를 바꾸는 scaling과 시간 간격 정렬도 서로 다른 작업입니다.

motion에는 {inserted:,}개의 빈 시간 칸이 추가되어 {raw_n:,}개 시점이 됐습니다. 실제 관측값은 {obs_n:,}개이며, 나머지는 원래 수치가 없거나 기록 자체가 없던 시점입니다. 새 칸을 만든 것은 관측값을 새로 측정한 것이 아닙니다. 180초를 초과하는 기록 간격에서는 구간을 끊어서 긴 공백 전체를 채우지 않았습니다.

motion에는 장비번호가 없어 환자 기준으로만 구간을 만들었습니다. 실제 장비 교체 경계를 모두 확인했다는 뜻은 아닙니다. 자세·재실·이탈은 코드 의미와 표현이 미확정인 부분이 있어 주 입력이나 강제 분할 기준으로 사용하지 않았습니다. 상태 전환 구간에 별도 조건을 둘지는 기업과 논의해야 합니다.

## 3. MA와 중앙값을 어떻게 계산했나

- MA3: (현재 값 + 1분 전 값 + 2분 전 값) / 3.
- MA5: 현재와 앞선 4개 시점의 평균.
- median3: 현재와 앞선 2개 시점의 중앙값.
- 해당 창의 값이 하나라도 없으면 계산 결과도 비워 둡니다. 구간 시작의 준비 기간도 비워 둡니다.
- 원래 값을 덮어쓰지 않습니다. 관측값과 처리값을 나란히 저장합니다.

이는 김주연님의 현재를 제외한 직전 5개 관측 평균과는 조건이 다릅니다. 이번 비교안은 현재를 포함하며 현재 관측이 사용 가능해진 뒤 계산합니다. 실제 통신 지연은 확인되지 않아 반영하지 못했습니다.

MA3는 전체 motion 시점 중 {available_ma:,}개에서 계산됐습니다. 평균 창이 길어지면 결측과 준비 기간 때문에 계산 가능한 시점이 더 줄어듭니다.

## 4. 부드러워졌지만 중요한 변화도 달라졌습니다

학습 데이터에서 네 방법이 모두 계산된 동일 시점·동일 인접 쌍을 비교했습니다. 평균 절대 변화량은 원래 {float(raw.mean_absolute_change):.4f}, MA3 {float(ma3.mean_absolute_change):.4f}, MA5 {float(ma5.mean_absolute_change):.4f}였습니다. 이 감소는 신호가 부드러워졌다는 근거이며 실제 기기 노이즈가 정확히 제거됐다는 증거는 아닙니다.

같은 비교 시점에서 원래 관측값이 0인 {int(ma3.observed_zero_common_count):,}곳 중 MA3 출력이 양수인 곳은 {int(ma3.observed_zero_positive_output_count):,}곳이었습니다. 여기서는 결측을 채운 것이 아니라 평균이라는 새 신호를 계산한 결과입니다. 원래 0은 raw 열에 그대로 남아 있습니다. 이 때문에 평균 신호만 남기지 않고 원래 신호도 모델 입력 후보로 보관했습니다.

세 후보 중 하나가 실제 데이터에서 가장 좋은 노이즈 제거 방법이라고 확정하지 않았습니다. 우선 MA3를 추가 특징으로 준비하고 MA5·median3는 비교안으로 남겼습니다. 3이라는 길이도 팀 공통 확정값이 아닙니다. 큰 값이나 급변이 실제 변화인지 기기 오류인지는 외부 근거가 필요합니다.

가상 정답 신호에 흔들림과 순간적인 튐을 더한 보조 시험도 했습니다. 처리 뒤 오차가 줄어드는지와 급변에 늦게 반응하는 모습을 볼 수 있지만, 이 결과를 실제 환자 신호의 복원 성능으로 해석하지 않습니다.

## 5. gateway와 반복 주기의 한계

gateway는 c05/c06/c08의 공식 의미와 c07 단위 대응이 불분명합니다. c07 표기가 바뀔 때마다 구간을 끊고 채널별로 같은 표기 구간 안에서만 MA를 계산했습니다. 학습 표에서 같은 표기가 이어진 원본 기록은 최대 12개였습니다. 따라서 gateway 그림은 짧은 계산 예시이며 연속된 생체 파형을 복원했다는 뜻이 아닙니다. gateway는 이번 모델 입력에서 제외했습니다.

motion의 결측 없는 최장 학습 구간은 34개 시점뿐이어서 60개 이상 연속 관측을 요구하는 Welch 분석 조건을 충족하지 못했습니다. {cycle_text} gateway도 같은 단위 표기의 충분한 연속 구간이 부족했습니다. MA 자체는 주기 검출 도구가 아닙니다. 반복 주기를 억지로 같게 만들지 않았습니다.

## 6. 길이와 결측을 함께 맞췄습니다

주 입력 한 개는 60초 간격의 15개 시점이고 다음 입력은 5개 시점 뒤에서 시작합니다. 15개 bin의 시간 범위는 (t-15분,t]이며 첫 시점 표시는 t-14분입니다. 첫 MA3에는 그보다 앞선 두 시점이 필요할 수 있습니다. 모든 계산 이력은 같은 session·split 안에 있습니다.

15개 중 실제 관측이 12개 이상(80%)이고 연속해서 비어 있는 칸이 2개 이상 없는 구간만 사용했습니다. 부족한 길이를 억지로 늘리는 padding은 적용하지 않았습니다. 15개 시점이 안 되는 구간은 후보에 들어오지 않습니다.

|split|후보|관측 부족 제외|연속 결측 제외|최종 입력|raw·MA3가 모두 완전한 입력|
|---|---:|---:|---:|---:|---:|
{chr(10).join(row)}

관측 부족 제외를 먼저 적용하므로 제외 사유는 중복 집계하지 않았습니다. 후보 구간은 서로 겹치므로 입력 수가 독립적인 사건 수는 아닙니다. 관측률과 연속 결측 기준은 비교용 가정입니다. `length_comparison.csv`에는 5/15/30개 시점의 수량 차이도 저장했습니다.

## 7. 모델 배열에서 결측을 구분하는 방법

배열은 [입력 수, 15, 6]입니다. 특징 순서는 다음과 같습니다.

1. raw_scaled: 원래 관측값을 train 중앙값/IQR로 scaling.
2. ma3_scaled: MA3를 자체 train 중앙값/IQR로 scaling.
3. raw_missing: 원래 값이 없으면 1.
4. ma3_missing: MA를 계산할 수 없으면 1.
5. age_since_observation_scaled: 같은 구간에서 마지막 실제 관측 이후 초 / 180. 상한 180초, 관측 이력이 없으면 배열에서는 0.
6. history_available: 실제 관측 이력이 있으면 1.

raw·MA3가 없는 칸은 배열 저장을 위해 scaling 후 숫자 0을 넣고 각각의 missing 표시를 1로 붙였습니다. 이 0은 원래 관측값 0도 아니고 복원한 측정값도 아닌 자리 표시입니다. NaN을 보존한 raw·MA3 사본과 관측 mask도 npz에 함께 저장했습니다. 모델이 이 표시를 이해하도록 구성해야 합니다. 원본의 결측 보존 방침을 바꿔 모든 빈칸을 추정한 것이 아닙니다.

## 8. 그림 읽는 방법

- `before_after_motion_motion_index_change.png`: 변화가 큰 학습 구간 중 최대 30개 시점을 확대합니다. MA3·MA5·이동 중앙값을 각각 한 행에 배치하고 왼쪽 처리 전과 오른쪽 처리 후를 같은 축에서 비교합니다. 필터는 전체 구간에서 계산한 값을 그대로 표시합니다.
- `before_after_motion_motion_index_missing.png`: 결측이 있는 구간입니다. 붉은 배경은 원래 관측값이 없는 시점입니다. 각 방법의 계산 가능한 시점 수를 표시합니다. 계산값이 없으면 그 이유를 그림 안에 적습니다.
- `before_after_gateway_...png`: 단위 표기를 바꾸지 않은 짧은 구간의 채널별 계산 예시입니다.
- `input_and_smoothing_summary.png`: 왼쪽은 품질 기준에 따라 남는 입력 수, 오른쪽은 같은 관측 쌍의 변화량입니다.
- `synthetic_before_after.png`: 정답을 아는 가상 신호에서 처리의 장단점을 확인한 보조 그림입니다.

## 9. 아직 완료한 것으로 말할 수 없는 내용

팀 공통 기준 합의, 새로운 기업 코멘트 전체 확인, 공식 채널·단위·sampling 규격 확인, 실제 장비 노이즈 정답 검증, 모델 학습과 임상 위험 평가가 남아 있습니다. notebook 실행 여부는 별도 실행 확인 기록을 참조합니다. AI 모델 적용 계획은 `model_plan.md`, 합의가 필요한 항목은 `team_decisions.md`에 정리했습니다.

## 방법을 확인한 공식 자료

- [pandas rolling](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.rolling.html): 이동창과 최소 관측 수.
- [pandas resample](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.resample.html): 시간 간격과 구간 표시 기준.
- [SciPy Welch](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html): sampling 주파수에 따른 스펙트럼 분석.
- [SciPy Lomb–Scargle](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.lombscargle.html): 불규칙한 관측 시각의 반복성 탐색.

개인정보가 포함된 상세 신호·입력 배열·행 추적·원본 hash는 private 폴더에만 저장합니다. 공유본은 코드·설명·식별자를 표시하지 않은 그림과 집계표입니다.
'''
    (doc_dir/'signal_processing_report.md').write_text(text,encoding='utf-8')
    return counts


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--result-dir',type=Path,required=True);p.add_argument('--doc-dir',type=Path,required=True)
    a=p.parse_args();write_report(a.result_dir,a.doc_dir)
