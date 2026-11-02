# 한정원 — 센서 데이터 전처리 및 학습 입력 구성

원본 센서·장비 데이터 5개를 읽어 **형식 통일 → 결측·중복·충돌 처리 → 환자·시각 통합 → 15분 특징 생성 → 시간순 학습 입력 준비**를 수행했습니다. 이 폴더에는 구현 코드, 처리 기준, 단계별 결과, 데이터 명세와 검증 기록을 정리했습니다.


## 생체신호 관련 시계열 신호처리 v2

원본·엄격 필터·초기 추정 추세를 분리했습니다. 새 유효 구간의 초기 추정은 준비 표본 부족을 표시하며 결측을 보간하지 않습니다. 과거 기준선·편차·변화량·관측률을 추가하고 학습 분할 경계에서도 상태를 초기화합니다. 탐색용 입력은 허용 특징 목록으로 구성하고 train에서만 변환 파라미터를 계산합니다. 라벨은 별도 감사로 분리해 자동 학습 승인을 하지 않습니다.

| 자료 | 위치 |
|---|---|
| 처리 기준·재실행 | [신호처리 안내](biosignal_processing/README.md) |
| v2 실행 결과와 그래프 | [실행 결과](biosignal_processing/RESULTS.md) |
| 보완 내용·남은 제약 | [UPGRADE.md](biosignal_processing/UPGRADE.md) |
| 신호처리·학습 입력·라벨 감사 | [처리 코드](biosignal_processing/process_signals.py), [입력 계약](biosignal_processing/model_inputs.py), [라벨 감사](biosignal_processing/label_audit.py) |
| 회귀 검사·독립 재계산 | [테스트](biosignal_processing/quality/test_results.txt), [저장 결과 검사](biosignal_processing/quality/independent_validation.json) |
| 채널별 v2 집계 | [channel_summary.csv](biosignal_processing/quality/channel_summary.csv) |

![v2 실제 연속 구간의 처리 경로](biosignal_processing/examples/signal_processing.png)

현재 자료는 분 단위 수치이며 채널별 심박/호흡 대응·단위가 미확정입니다. 초기 추정의 출력 증가를 임상 정확도 개선으로 해석하지 않습니다. ECG/PPG/호흡 파형이나 HRV 분석은 별도 원시 데이터가 필요합니다. 환자별 상세 신호·특징·라벨 감사 표는 개인 실행 환경에 보관합니다.

## 자료 구성

| 자료 | 클릭해서 확인 |
|---|---|
| 전체 전처리 과정·단계별 결과 | [전처리 과정](docs/preprocessing_process.md) |
| 8개 특징·품질 조건·학습 분할·표준화 | [특징 및 모델 입력](docs/features_and_model_input.md) |
| 판단 기준·어려웠던 점·남은 제약 | [전처리 판단 기록](docs/preprocessing_decisions.md) |
| 원본 열·표준 열·단위·코드·결측 의미 | [데이터 명세](data_dictionary.md) |
| 전체 집계와 데이터 품질 | [품질 보고서](quality_report.md) |
| 사용 방법과 서비스 연결 | [상세 안내서](docs/pipeline_guide.md) |
| 검증 범위와 재실행 | [검증 기록](docs/validation.md) |
| 전처리·검증 코드 | [preprocess.py](preprocess.py), [verify_outputs.py](verify_outputs.py) |
| 설정·패키지 | [config.json](config.json), [requirements.txt](requirements.txt) |
| 기계 판독 실행 기록 | [summary.json](quality/summary.json), [독립 검사](quality/independent_validation.json) |
| 열별 타입·결측 수·고유값 | [column_profile.csv](quality/column_profile.csv) |
| train에서 계산한 변환 파라미터 | [preprocessor.json](ml/preprocessor.json) |
| 그래프 수치·재생성 코드 | [chart_data.json](visualization/chart_data.json), [render_results.ps1](visualization/render_results.ps1) |
| 공유 파일 체크섬 | [code_manifest.json](code_manifest.json) |

## 1. 센서 기록 처리 결과

날짜·결측·범주 표현을 통일한 뒤 같은 시각의 기록을 조사했습니다. 동일값 중복은 초과 행만 제외하고, 값이 충돌하면 해당 센서의 그 시각 전체를 격리했습니다. 충돌 시간키와 원본 행번호는 추적할 수 있게 남겼습니다.

| 센서 | 읽은 행 | 동등 중복 제외 | 충돌 격리 | 분석용 정제 행 |
|---|---:|---:|---:|---:|
| gateway | 181,631 | 564 | 2,864 | 178,203 |
| motion | 182,000 | 494 | 3,012 | 178,494 |

![센서 기록 처리 내역](figures/01_sensor_row_processing.png)

장비 이벤트 2,559행은 같은 시각에 여러 작업이 존재할 수 있어 보존하고 검토 표시를 했습니다. 자세한 처리 근거는 [전처리 과정](docs/preprocessing_process.md), 수치는 [센서 처리 집계 CSV](sample_results/summary/sensor_row_processing.csv)에 있습니다.

## 2. 통합 데이터와 학습 구간

환자 1,000명에 대해 환자·시각 통합표 180,000행을 만들었습니다. 1분 통합표는 실제로 나타난 시간키의 합집합이고, 15분 특징은 각 구간의 움직임·재실·이탈 상태를 요약합니다.

| 단계 | 결과 |
|---|---:|
| 환자·시각 통합표 | 180,000행 |
| 15분 특징 전체 | 12,909구간 |
| 관측수·관측률·입원일 조건 통과 | 9,874구간 |
| 시간 분할 경계까지 반영한 최종 대상 | 9,846구간 |
| train / validation / test | 5,849 / 2,165 / 1,832구간 |

![특징 구간과 학습 분할](figures/02_feature_windows_and_splits.png)

이 표의 센서 행·시간키·구간은 서로 다른 단위입니다. 최종 학습 적격 여부는 `ml/split_manifest.csv`를 기준으로 합니다. [단계별 집계](sample_results/summary/feature_window_stages.csv)와 [시간 분할 CSV](sample_results/summary/training_split.csv)에 근거 수치를 제공합니다.

## 3. 결측·미확인 정보

원시 측정값을 보간하거나 평활화하지 않았습니다. 빈값과 실제 0을 구별하고, 해석할 수 없는 단위·코드는 미확정 상태로 남겼습니다. 아래 비율은 각 정제 센서 표를 분모로 계산한 품질 현황입니다. 항목끼리 겹칠 수 있어 합산하지 않습니다.

![결측 및 미확정 정보 현황](figures/03_data_quality_indicators.png)

Gateway 헤더가 없어 수치 채널 의미를 임의 확정하지 않았습니다. 숫자 자세·성별 코드와 부동시간 단위도 기업 확인이 필요합니다. [품질 현황 CSV](sample_results/summary/data_quality_indicators.csv)와 [데이터 명세](data_dictionary.md)를 함께 확인합니다.

## 4. 어떤 특징을 만들었는가

기본 특징은 움직임 **평균·표준편차·최솟값·최댓값·0 비율·연속 1분 절대변화량 평균**, **재실 비율·이탈 비율**의 8개입니다. 특징별 결측 표시를 추가합니다. 관측률·충돌 건수·부동시간·gateway 채널 통계도 탐색용으로 제공합니다.

최소 유효 움직임 10개, motion 관측률 2/3 이상과 입원일 조건은 초기 데이터 품질 기준입니다. 임상 위험 임계값이 아닙니다. 학습용 특징 복사본의 결측 대체 중앙값과 IQR은 train에서만 계산합니다. [특징 및 모델 입력](docs/features_and_model_input.md)에 정의·공식·제외 사유를 자세히 설명했습니다.

## 5. 재실행

Python 3.12 환경에서 검증했습니다. 원본 5개를 개인 환경의 `HAN_JEONGWON/data/raw/`에 넣습니다.

```bash
cd HAN_JEONGWON
python -m pip install -r requirements.txt
python preprocess.py --input-dir data/raw --output-dir results_private
python verify_outputs.py --output-dir results_private
```

파이프라인 검사 15개와 저장 결과 재계산 검사 69개가 통과했습니다. 검사 범위와 한계는 [검증 기록](docs/validation.md)에 있습니다.

## 6. 실행하면 생성되는 상세 결과

아래는 `results_private/` 아래에 생성되는 파일입니다. 환자·장비 식별자가 있는 상세 표와 원본은 개인 실행 환경에 보관하고, 저장소에는 코드·설명·집계 결과를 공유했습니다.

| 생성 경로 | 한 행의 단위와 용도 |
|---|---|
| `clean/` | 센서 이벤트·환자/장비 목록·장비/간호 이벤트·기존 평가의 정제 표 |
| `features/patient_sensor_1min.csv` | 환자·실제 시각, 측정값과 결측·충돌 표시 |
| `features/patient_features_15min.csv` | 환자·15분 구간, 통계·변화량·품질 특징과 분할 전 적격 여부 |
| `ml/motion_features_unscaled.csv` | 최종 적격 구간의 변환 전 기본 특징과 split |
| `ml/train_scaled.csv`, `ml/validation_scaled.csv`, `ml/test_scaled.csv` | 최종 학습·검증·시험 입력 |
| `ml/split_manifest.csv` | 모든 구간의 최종 적격 여부와 분할 경계 제외 표시 |
| `quality/row_audit.csv` | 원본 행의 제외·격리·검토 사유 |
| `quality/label_alignment_audit.csv` | 판정과 특징 종료시각의 일치 및 후보 조건 |

## 현재 결과의 범위

실제 센서 범위는 2026-06-01~06-08이며 환자당 약 3시간입니다. 기존 위험평가·판정은 학습 입력과 분리했습니다. 모델 학습·임상 위험도 판정·알림 발송·SmartBIG 배포를 완료한 단계는 아니며, 데이터 정제와 비지도 이상탐지 입력 구성을 마친 상태입니다. 미확정 항목과 다음 확인 사항은 [전처리 판단 기록](docs/preprocessing_decisions.md)에 있습니다.
