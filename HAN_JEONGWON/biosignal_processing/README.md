# 생체신호 관련 시계열의 신호처리

기존 전처리 결과에 **채널별 품질 검사 → 연속 구간 분리 → 과거 방향 필터 → 변화·추세 특징 → 15분 특징 집계**를 추가했습니다. 사용자 설명에 따르면 심박·호흡 관련 자료이지만, 각 채널과 물리량·단위의 대응은 아직 확인되지 않았습니다. 따라서 결과는 generic 채널명으로 제공합니다. 임상적으로 검증된 심박/호흡 분석 결과나 위험도 판정은 아닙니다.

## GitHub에서 확인하는 자료와 개인 실행 결과

이 폴더에는 신호처리 코드·설명·집계 검증 결과·식별자가 표시되지 않은 그래프를 공유했습니다. 아래의 `signals/`, `features/`, `examples/signal_examples.csv`는 **재실행 시 개인 환경에 생성되는 상세 결과**이며 GitHub에는 포함하지 않았습니다. 그래프의 수치를 원본 환자 정보와 연결한 예시 CSV도 개인 환경에 보관합니다.

처음 실행할 때는 `HAN_JEONGWON` 폴더에서 기존 전처리로 입력을 만든 뒤 다음 명령을 사용합니다.

```bash
python preprocess.py --input-dir data/raw --output-dir results_private
python biosignal_processing/process_signals.py --input-dir results_private --output-dir biosignal_processing/results_private
python -m unittest discover -s biosignal_processing -p test_signals.py -v
```

이미 `results_private/features/patient_sensor_1min.csv`가 있다면 첫 명령은 생략합니다. 위 경로는 원본 `data/raw`나 기존 전처리 결과를 덮어쓰지 않습니다. [실행 결과](RESULTS.md)와 [실제 신호 그래프](examples/signal_processing.png)를 먼저 확인할 수 있습니다.

## 먼저 확인한 데이터 한계

실제 관측은 환자별 1분 간격의 숫자 기록입니다. 분 단위 수치의 변화와 추세를 분석할 수 있지만, 이 숫자만으로 심전도·PPG·호흡 원시 파형이나 박동 간격을 복원할 수는 없습니다. ECG R-peak, RR interval 기반 HRV, 호흡 주기별 특징은 해당 원시 파형 또는 박동 간격 데이터가 있어야 수행합니다. value_1을 심박, value_3을 호흡으로 임의 확정하지 않았습니다.

수집주기 60초의 샘플링 주파수는 약 0.0167Hz이고 균일 샘플링에서 Nyquist 주파수는 약 0.00833Hz입니다. 이것은 관측 가능한 숫자 시계열의 주파수 한계이며, 숫자의 물리적 단위가 Hz라는 뜻은 아닙니다. 저주기 데이터를 고주기로 보간해도 잃어버린 파형 정보가 만들어지지 않습니다. 실제 원시 수집률·집계 방식·장비 내 필터도 확인해야 합니다.

## 수행한 처리와 선택 이유

1. **원본 분리 보존:** raw_value는 그대로 두고 median_trailing, smoothed를 별도 생성합니다. 실제 이상 징후를 지울 수 있어 원본에 필터값을 덮어쓰지 않습니다.
2. **품질에 따른 사용 구분:** gateway quality가 GOOD/FAIR인 기록만 필터에 사용합니다. POOR/INVALID/미확인은 원본을 유지하되 필터 입력에서 제외합니다. 이 문자열의 의미는 잠정적인 품질 정책이며 기업 확인 후 설정을 바꿔야 합니다. motion에는 별도 gateway 품질 문자열을 적용하지 않습니다.
3. **연속 구간 분리:** 환자·장비·단위가 바뀌거나, 시간 간격이 60초가 아니거나, 결측·충돌·품질 부적합이 나오면 필터 상태를 초기화합니다. 다른 환자·장비 또는 불연속 시각을 이어 처리하지 않습니다.
4. **과거 3표본 중앙값:** 현재와 직전의 유효 측정으로 순간적인 흔들림을 완화하는 후보값을 만듭니다. 유효 연속 표본이 부족하면 계산하지 않습니다. 미래 값을 쓰는 중심 이동창은 사용하지 않습니다. 원본의 실제 급변도 완화할 수 있으므로 임상 알림을 이 값 하나로 판단하면 안 됩니다.
5. **EWMA 추세:** 중앙값 필터의 결과에 `현재 추세=0.3×현재값+0.7×직전 추세`를 적용합니다. alpha=0.3과 창 길이는 초기 실험 설정이며, 최적화·임상 검증된 값이 아닙니다. 추세가 늦게 반응하는 지연이 있습니다.
6. **원본 변화량·잔차:** 유효하고 연속된 원본값의 분당 차이, 원본과 완화값의 차이(residual)를 따로 남깁니다. 필터가 가릴 수 있는 급변을 원본 경로에서도 확인하도록 했습니다.
7. **급변·평탄 후보 표시:** 현재값보다 앞선 5표본의 IQR 경계로 통계적 급변 후보를 표시합니다. 과거 IQR이 0이면 나눗셈을 하지 않고 평탄 기준선 이탈로 구분합니다. 같은 값이 5회 이상 이어지면 flatline 후보로 남깁니다. 정상 안정 상태도 해당할 수 있어 오류나 환자 위험으로 단정하지 않습니다. 후보값은 삭제하지 않습니다.
8. **구간 특징:** 원본/완화값의 평균·표준편차, 원본 범위, 평균 절대/부호 변화량, 잔차 RMS, 급변·평탄 후보 건수, 관측률과 제외 사유를 15분 단위로 집계합니다. 원본·완화 통계를 동시에 제공합니다.

수치 채널2는 보고 단위가 mL/rpm/%로 섞여 있어 단위를 분리하고, 보고 단위가 없으면 필터 입력에서 제외했습니다. 단위가 달라진 경계에서도 필터를 재시작합니다. 그 단위가 실제 채널2에 대응한다는 해석 자체가 미확정이므로 탐색용 결과입니다. 채널1/3도 물리량과 단위가 미확정 상태입니다.

## 결과 파일을 보는 순서

| 경로 | 내용 |
|---|---|
| `examples/signal_examples.csv` | 실제 관측 중 연속 구간 예시. Excel에서 원본·필터값·변화량 확인 |
| `examples/signal_processing.png` | 실제 예시의 원본값·중앙값·EWMA 추세 그래프 |
| `features/gateway_channel_1_15min.csv` | 첫 번째 gateway 수치 채널의 구간 특징 |
| `features/gateway_channel_3_15min.csv` | 세 번째 gateway 수치 채널의 구간 특징 |
| `features/gateway_channel_2_15min.csv` | 혼합 보고 단위를 나눈 두 번째 채널 특징 |
| `features/motion_15min.csv` | 움직임 신호의 구간 특징 |
| `features/all_channels_15min.csv` | 위 결과를 세로 결합. channel과 unit_group을 함께 사용 |
| `signals/*.csv.gz` | 모든 시각의 원본·처리값·품질 표시. 압축 해제 후 CSV로 열기 |
| `quality/summary.json` | 처리량·관측 간격·원본 보존 검사 |
| `quality/test_results.txt` | 미래정보 차단·결측/단위 경계 등 회귀 검사 기록 |

signals 결과에는 결측/품질 부적합 시각도 남깁니다. 해당 시각의 smoothed는 결측이고, 다음 유효 연속 구간에서 준비 표본을 다시 모읍니다. 보간이나 앞선 값의 무기한 전달은 하지 않습니다.

## 주요 열

- raw_value: 원본 수치. 필터 적용 여부와 무관하게 보존
- valid_input: 해당 채널에서 필터에 사용 가능한 값인지
- processing_status: processed, filter_warmup, missing, conflict, quality_rejected, unit_unconfirmed
- segment_id: 환자/장비/단위/결측/시간 경계로 나눈 연속 구간 식별자
- median_trailing / smoothed: 과거 방향 중앙값 / EWMA 추세
- delta_raw_per_minute: 같은 유효 연속 구간의 원본 변화량. 분당 수치이며 채널 물리 단위는 미확정
- residual_raw_minus_smoothed: 원본 - 완화값
- spike_candidate / departure_from_flat_baseline / flatline_candidate: 통계·수집 상태 점검용 후보. 진단값 아님
- coverage: 유효 관측수 / 기대 15개. 단위별 표는 해당 단위 관측의 전체 시간창 대비 비율
- quality_eligible: 유효 관측수와 입원일 기준을 통과한 구간. 정상 확정 또는 모델 학습 적격을 보장하지 않음
- clinical_model_eligible: 현재는 false. 채널 의미와 단위가 미확정이므로 임상 모델 입력 확정을 보류

결측/충돌/품질 부적합 표시는 겹칠 수 있으므로 건수를 단순 합산하지 않습니다. processing_status는 충돌→결측→품질→단위→준비 구간의 우선순위로 한 가지 이유를 표시합니다. 구간 평균은 유효 표본만 사용하며, 같은 환자·장비·채널·보고 단위끼리 집계합니다. 시간 단절을 가로지르는 차분은 계산하지 않지만, 한 15분 창에 여러 유효 연속 조각이 있으면 창의 요약 통계는 그 유효값들을 함께 요약합니다.

## 재실행과 검증

```bash
python -m pip install -r requirements.txt
python process_signals.py --input-dir ../results_private --output-dir results_private
python -m unittest discover -s . -p test_signals.py -v
```

기존 전처리의 1분 통합표가 입력입니다. 기존 전처리 데이터나 학습용 파일을 덮어쓰지 않으며, 이번 신호 특징을 기존 모델 입력에 자동 합치지도 않았습니다. 결합할 경우 환자·장비·시각·단위와 학습 분할 경계를 먼저 정해야 합니다.

미래값을 바꿔도 과거 필터 결과가 같음을 검사하고, 중앙값/EWMA를 독립적으로 다시 계산합니다. 결측·시간 단절·품질·장비·단위 변경 시 초기화, 원본 보존, 완전 결측 입력과 평탄 신호 처리, 구간 종료시각과 이벤트의 관계도 검사합니다.

## 기업에 확인할 항목

심박/호흡이 어느 채널인지, bpm·회/분 등 단위, 순간 측정인지 분 평균인지, 원시 파형/박동 간격 데이터가 별도로 있는지, 실제 샘플링 주파수와 품질 코드 정의가 필요합니다. 확인되면 채널명을 확정하고 임상/장비 규격에 맞는 유효범위·필터와 파형 처리 경로를 추가할 수 있습니다.

## 기술 근거

- [pandas rolling](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.rolling.html): 후향 이동창
- [pandas EWMA](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.ewm.html): 재귀 지수평활
- [MathWorks sampling/resampling](https://www.mathworks.com/help/signal/ug/resample-uniformly-sampled-signals.html): 샘플링률·Nyquist 및 anti-aliasing의 관계


그래프 재생성은 이 폴더에서 `powershell -NoProfile -ExecutionPolicy Bypass -File plot_examples.ps1 -Root results_private`를 사용합니다. 개인 실행 결과의 CSV를 읽으며 공유된 PNG를 덮어쓰지 않습니다.
