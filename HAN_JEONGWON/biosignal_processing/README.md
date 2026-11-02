# 생체신호 관련 시계열 신호처리 v2

기존 정제된 1분 통합표를 입력으로 받는 **과거·현재 정보 기반** 신호처리입니다. 원본값·엄격 필터·초기 추정 추세를 분리하고, 품질·단위·환자·장비·시간·학습 분할 경계를 검사합니다. 채널별 심박/호흡 대응과 단위는 미확정이며 임상 판정·파형 복원·HRV 분석은 포함하지 않습니다.

**공유 상태:** 이 갱신은 v2 코드·일반 처리 기준·가상 입력 테스트 결과입니다. 기존 examples/signal_processing.png와 quality/summary.json, channel_summary.csv는 이전 v1 결과이며 v2 성능이나 처리량으로 해석하지 않습니다. 새 v2 실측 집계·그래프는 별도 승인 전까지 로컬에 유지합니다.

## 자료

| 확인할 내용 | 위치 |
|---|---|
| 실행 결과와 실제 예시 | [RESULTS.md](RESULTS.md) |
| 보완한 기준과 남은 제약 | [UPGRADE.md](UPGRADE.md) |
| 신호처리 구현 | [process_signals.py](process_signals.py) |
| 학습 입력 허용 목록·train 전용 변환 | [model_inputs.py](model_inputs.py) |
| 라벨 적합성 감사 | [label_audit.py](label_audit.py) |
| 가상 데이터 회귀 검사 | [test_signals.py](test_signals.py) |
| 설정·패키지 | [config.json](config.json), [requirements.txt](requirements.txt) |
| 이전 v1 실행 기록 | [v1 summary.json](quality/summary.json) |
| 회귀 테스트 기록 | [test_results.txt](quality/test_results.txt) |
| 이전 v1 채널별 집계 | [v1 channel_summary.csv](quality/channel_summary.csv) |

## 두 가지 처리값

`raw_value`는 입력값을 그대로 보존합니다. `smoothed`는 연속 유효 표본이 충분해진 뒤 후향 중앙값과 EWMA를 적용하는 엄격 경로입니다. `online_trend`는 새 유효 연속 구간에서도 현재와 과거에 존재하는 표본만으로 시작하는 별도 경로입니다. 준비 표본이 부족할 때는 `online_provisional=true`로 표시합니다.

초기 추정을 추가한 것은 유효한 현재 측정이 있는데 준비 구간이라 결과가 없던 문제를 줄이기 위한 것입니다. 정확도가 높아졌다거나 신뢰할 수 있는 출력이 늘었다는 의미는 아닙니다. 준비 이후에도 초기화 이력이 달라 두 추세가 완전히 같지는 않습니다. 원본·엄격값·초기 추정·품질 표시를 함께 확인해야 합니다.

결측·충돌·품질 부적합·단위 미확인 시각은 두 경로 모두 출력하지 않습니다. 결측을 보간하거나 이전 값을 전달하지 않으며 `is_imputed=false`를 남깁니다. 환자·장비·단위·시간이 바뀌거나 train/validation/test 경계를 지나면 상태를 초기화합니다. POOR/INVALID/미확인 품질은 필터 입력에서 제외하는 보수적인 설정이며, 공식 품질 정의는 기업 확인이 필요합니다.

## 변화·기준선 특징

현재값보다 앞선 관측만으로 IQR 급변 후보와 과거 기준선을 계산합니다. 과거 IQR이 0인 구간은 나눗셈하지 않고 기준선 이탈 표시로 구분합니다. 원본 변화량, 엄격/초기 추정 잔차, 원본-과거 기준선 편차, 평탄 후보도 남깁니다. 이 표시는 실제 환자 이상·측정 오류·임상 경보의 확정 판정이 아닙니다.

15분 구간 특징에는 원본·각 추세의 통계, 관측률, 준비 구간 비율, 잔차 RMS, 원본 범위·변화량·0 비율을 포함합니다. `raw_zero_ratio`의 분모는 유효 관측수이고, 관측률 분모는 기대 수집수입니다. 결측을 정상값으로 세지 않습니다. 서로 다른 단위는 같은 특징 행이나 모델 변환 그룹으로 합치지 않습니다.

창 안에 여러 유효 연속 조각이 있으면 통계는 관측된 유효값을 함께 요약하지만 차분은 단절 경계를 넘지 않습니다. 기준선·EWMA도 학습 분할 경계를 넘지 않습니다. 미래 값을 쓰는 중심 이동창·양끝 선형 보간·앞뒤 방향 필터·전체 시리즈 표준화는 사용하지 않습니다.

## 탐색용 학습 입력과 라벨

기존 전처리의 `ml/split_manifest.csv`에 정의된 시간 분할을 읽고 **신호처리 전부터 상태를 분리**합니다. 새 입력은 각 신호의 품질 기준을 적용하므로 기존 움직임 전용 데이터의 학습 행 수와 달라집니다. 기존 manifest의 경계 첫 창 제외 정책을 그대로 복사하지는 않으며, 대신 경계에서 모든 신호 상태를 초기화합니다.

모델용 X는 model_inputs.py의 허용 특징 목록으로만 만듭니다. 환자/장비/시간은 추적용이며, 기존 점수·판정·향후 장비 이벤트는 입력에 합치지 않습니다. 중앙값 대체와 IQR 변환은 채널·단위별 적격 train에서만 계산하고, 다른 분할에 고정 적용합니다. 특징 결측 표시는 별도 열입니다. 원본 센서값을 덮어쓰지 않습니다. 원본 0은 수학적 0으로 요약하며 임상 의미는 단위 확인이 필요합니다.

이 데이터는 generic 채널의 **비지도 탐색용**입니다. 임상 모델·정상 확정 데이터로 승인한 결과가 아니며 `clinical_model_eligible=false`입니다. 신규 환자 일반화는 별도 그룹 분할 검증이 필요합니다.

라벨은 출처·확정 상태·관측기간과의 관계를 별도 감사합니다. 대기·시나리오·관측 범위 밖 라벨은 자동 학습에 넣지 않습니다. 관리자 확정이고 시각이 겹쳐도 판정 의미와 예측 기간이 미확정이어서 `approved_for_training=false`로 둡니다. 라벨을 하루 전체로 확대하지 않으며, 미래 판정을 쓸 경우 먼저 예측 기간을 정의해야 합니다.

## 재실행

HAN_JEONGWON 폴더에서 기존 전처리를 먼저 실행해 입력을 준비합니다.

```bash
python -m pip install -r biosignal_processing/requirements.txt
python biosignal_processing/process_signals.py --input-dir results_private --output-dir biosignal_processing/results_private
python -m unittest discover -s biosignal_processing -p test_signals.py -v
```

입력에는 `features/patient_sensor_1min.csv`와 `ml/split_manifest.csv`가 필요합니다. split_manifest가 없으면 분할 격리는 검증되지 않으며 탐색용 모델 입력은 생성되지 않습니다. 라벨 원본 `clean/label_history.csv`가 없으면 해당 감사만 미수행으로 남깁니다.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File biosignal_processing/plot_examples.ps1 -Root biosignal_processing/results_private
```

개인 실행 결과에는 `signals/*.csv.gz`, `features/*_15min.csv`, `model_inputs/<채널·단위>/<분할>.csv`, `quality/label_audit.csv`, `examples/signal_examples.csv`가 생성됩니다. GitHub에는 v2 코드·설명·가상 입력 회귀 테스트를 공유하며, 새 실제 데이터 기반 집계·그래프와 환자별 표는 로컬에 유지합니다.

## 검증과 남은 과제

가상 입력에서는 미래 변경 불변, 두 경로 초기화, 결측 비보간, 단위/품질 경계, 분모, train 전용 변환, 라벨 미승인을 검사합니다. 실제 저장값에서는 행수·경계·원본·모델 변환값과 분할을 다시 확인했습니다. 테스트 통과와 출력 가용률은 임상 성능 검증이 아닙니다.

창 길이·평활 계수·품질 정책은 초기 설정입니다. 실제 사건 라벨로 급변 보존·탐지 지연·오경보를 검증해야 합니다. 현재 수집 간격에서는 분 단위 추세만 다루며 ECG/PPG/호흡 파형·박동 간격 분석에는 별도 원시 데이터가 필요합니다.
