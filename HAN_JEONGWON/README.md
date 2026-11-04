# 한정원 — 센서 전처리부터 SmartBIG 이상·위험 모니터링까지

기업 Raw Data를 활용해 **센서데이터 수집 → 전처리 → 시계열 신호처리·특징 생성 → 이상탐지 → 위험도 판단 → SmartBIG 대시보드·알림**으로 이어지는 AI 서비스를 목표로 합니다. 아래 자료는 이 개발 흐름에 맞춰 배치했습니다.

| 개발 단계 | 현재 상태 | 이 페이지에서 확인할 내용 |
|---|---|---|
| Raw Data 구조 파악·전처리 | 구현·실행 및 처리 검증 | 1~2단계: 원본 문제, 처리 기준, 전후 결과 |
| 시계열 신호처리·특징·AI 입력 | 탐색용 프로토타입 구현·검증 | 3~4단계: 처리 그래프, 특징과 시간 분할 |
| 정상·이상 패턴 모델링 | 후속 개발 | 5단계: 기준 모델·AI 비교와 평가 계획 |
| 환자별 위험도·우선순위 | 기업 기준 확인 후 개발 | 6단계: 판단 기준과 품질 구분 |
| SmartBIG·대시보드·알림 | 후속 연계 | 7단계: 서비스 연결 흐름 |
| 재실행·결과 파일·상세 자료 | 제공 | 8~10단계: 실행 명령과 문서 링크 |

자료에 표시한 수치는 이 폴더의 실행 결과이며, 탐지 성능이나 환자 위험의 임상 검증 수치가 아닙니다.

## 1. 기업 Raw Data 구조 파악

기업에서 제공받은 장비·센서 CSV와 환자·장비 목록, 기존 위험평가 Excel 등 원본 5개를 확인했습니다. 파일별 구분자·헤더 위치·날짜 표현·열의 의미와 실제 관측 범위를 조사한 뒤 읽기 규칙을 정했습니다.

| 전처리 전 확인한 문제 | 적용한 기준 | 처리 후 확인할 결과 |
|---|---|---|
| 파일별 구분자·헤더·날짜 형식이 다름 | 파일별 읽기 규칙과 시간 표현 통일 | 정제 표와 [데이터 명세](data_dictionary.md) |
| 공백·NULL·N/A 등 결측 표현이 다름 | 결측 표현 통일, 실제 0과 구분 | 결측 표시와 [품질 보고서](quality_report.md) |
| 같은 시각에 같은 값 또는 다른 값이 기록됨 | 동등 중복은 초과 행 제외, 충돌은 해당 센서·시각 격리 | 정제 행 수와 원본 행 감사 기록 |
| 장비번호 공유와 시간 불일치 | 환자·장비 복합키로 연결, 입원일 이전 기록은 표시 | 환자·시각 통합표와 품질 조건 |
| 게이트웨이 채널·단위·일부 코드 의미 미확정 | 원문과 미확정 상태 보존, 기업 확인 항목 정리 | generic 채널별 탐색 결과 |

실제 관측 범위는 2026-06-01~06-08이고 환자당 약 3시간입니다. 파일명만으로 6월 13일까지 연속 관측했다고 해석하지 않았습니다. 채널별 심박·호흡 대응과 단위는 공식 확인이 필요합니다.

자세한 내용: [데이터 명세](data_dictionary.md), [전처리 판단 기록](docs/preprocessing_decisions.md).

## 2. 데이터 정제·전처리와 전후 결과

날짜·결측·범주 표현을 통일한 뒤 같은 시각의 기록을 조사했습니다. 동일값 중복은 초과 행만 제외하고, 값이 충돌하면 해당 센서의 그 시각 전체를 격리했습니다. 충돌 시간키와 원본 행번호는 추적할 수 있게 남겼습니다.

| 센서 | 읽은 행 | 동등 중복 제외 | 충돌 격리 | 분석용 정제 행 |
|---|---:|---:|---:|---:|
| gateway | 181,631 | 564 | 2,864 | 178,203 |
| motion | 182,000 | 494 | 3,012 | 178,494 |

![센서 기록 처리 내역](figures/01_sensor_row_processing.png)

장비 이벤트 2,559행은 같은 시각에 여러 작업이 존재할 수 있어 보존하고 검토 표시를 했습니다. 자세한 처리 근거는 [전처리 과정](docs/preprocessing_process.md), 수치는 [센서 처리 집계 CSV](sample_results/summary/sensor_row_processing.csv)에 있습니다.

### 결측·미확인 정보의 처리

기초 정제 단계에서는 원시 측정값을 보간하거나 평활화하지 않았습니다. 이후 3단계 신호처리는 원본을 유지한 별도 파생 결과로 생성합니다. 빈값과 실제 0을 구별하고, 해석할 수 없는 단위·코드는 미확정 상태로 남겼습니다. 아래 비율은 각 정제 센서 표를 분모로 계산한 품질 현황입니다. 항목끼리 겹칠 수 있어 합산하지 않습니다.

![결측 및 미확정 정보 현황](figures/03_data_quality_indicators.png)

Gateway 헤더가 없어 수치 채널 의미를 임의 확정하지 않았습니다. 숫자 자세·성별 코드와 부동시간 단위도 기업 확인이 필요합니다. [품질 현황 CSV](sample_results/summary/data_quality_indicators.csv)와 [데이터 명세](data_dictionary.md)를 함께 확인합니다.

## 3. 시계열 분석·신호처리

정제·시간 정렬 결과를 입력으로, 과거 방향의 3표본 중앙값과 EWMA를 적용했습니다. 원본·엄격 필터·초기 추정 추세를 분리했습니다. 새 유효 구간의 초기 추정은 준비 표본 부족을 표시하며 결측을 보간하지 않습니다. 과거 기준선·편차·변화량·관측률을 추가하고 학습 분할 경계에서도 상태를 초기화합니다. 탐색용 입력은 허용 특징 목록으로 구성하고 train에서만 변환 파라미터를 계산합니다. 라벨은 별도 감사로 분리해 자동 학습 승인을 하지 않습니다.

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

## 4. 특징 생성·AI 학습 입력 준비

기본 특징은 움직임 **평균·표준편차·최솟값·최댓값·0 비율·연속 1분 절대변화량 평균**, **재실 비율·이탈 비율**의 8개입니다. 특징별 결측 표시를 추가합니다. 관측률·충돌 건수·부동시간·gateway 채널 통계도 탐색용으로 제공합니다.

최소 유효 움직임 10개, motion 관측률 2/3 이상과 입원일 조건은 초기 데이터 품질 기준입니다. 임상 위험 임계값이 아닙니다. 학습용 특징 복사본의 결측 대체 중앙값과 IQR은 train에서만 계산합니다. [특징 및 모델 입력](docs/features_and_model_input.md)에 정의·공식·제외 사유를 자세히 설명했습니다.

15분은 순간값의 흔들림과 지속적 변화를 구간 통계로 함께 보기 위한 초기 집계 단위입니다. 최적값으로 확정한 것은 아니며 실제 사건 길이·알림 지연 요구에 맞춰 조정합니다. 원시 센서의 빈칸은 보간하지 않고, 모델 입력 복사본에서만 train 기준으로 결측을 대체합니다.

신호처리 v2에서는 원본·추세·잔차·변화량·관측률·초기 추정 비율 등을 채널·단위별로 구성합니다. 허용된 특징만 입력에 포함하고 기존 점수·라벨·미래 이벤트를 제외합니다. 자세한 정의는 [신호처리 안내](biosignal_processing/README.md)를 따릅니다.

### 환자·시간 통합 및 1차 움직임 입력 결과

아래 집계는 기초 전처리에서 만든 **1차 움직임 전용 입력** 기준입니다. 신호처리 v2 입력은 채널·단위별로 따로 구성하므로 같은 행 수를 적용하지 않습니다.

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

## 5. 정상·이상 패턴 분석과 이상탐지 개발 — 다음 단계

현재는 분석 입력과 급변·평탄 후보 표시까지 준비했습니다. 이 표시는 확정된 환자 이상이나 임상 위험 판정이 아닙니다. 이상탐지 모델 학습·성능 평가·운영 임계값 결정은 후속 작업입니다.

1. 기업과 채널·단위·품질 코드, 실제 사건·판정 시점과 라벨 의미를 확인합니다.
2. 규칙 기반 기준 모델과 비지도 이상탐지 모델을 같은 평가 조건에서 비교합니다. 신뢰할 수 있는 라벨이 확보되면 지도학습 후보도 검토합니다.
3. 시간순 평가를 유지하고, 신규 환자에 대한 성능은 별도 환자 그룹 분할로 확인합니다.
4. 사건 탐지율·오경보·탐지 지연과 원본 급변 보존 여부를 평가한 뒤 모델과 임계값을 선택합니다.

15분 집계와 필터 설정은 초기 실험 기준입니다. 서비스가 요구하는 알림 속도에 맞춰 창 길이와 갱신 주기를 검토해야 하며, 현재 자료로 초 단위 탐지를 검증한 것은 아닙니다.

## 6. 환자별 위험도·우선순위 판단 — 다음 단계

모델의 이상점수를 바로 환자 위험도로 사용하지 않습니다. 기업이 확인한 사건 정보와 운영 기준에 따라 점수의 의미와 임계값을 검증한 뒤 환자별 위험 수준과 관리자 확인 우선순위로 연결할 계획입니다.

데이터 부족·센서 품질 문제는 환자 위험과 구분하여 표시하고, 판단 시각·근거 특징·모델 버전·품질 상태를 함께 남깁니다. 기존 위험평가와 판정 자료는 모델 입력과 분리하며, 라벨 적합성을 먼저 검토합니다.

## 7. SmartBIG AI 워크플로우·대시보드·알림 — 연계 계획

기업의 SmartBIG에서 아래 흐름으로 연결하는 것이 최종 목표입니다. **현재 저장소에 구현된 범위는 전처리·신호처리·탐색용 AI 입력 준비까지**이며, SmartBIG 실제 실행·모델 추론 서비스·위험도 판단·알림 발송은 아직 구현·검증하지 않았습니다. 아래는 연계 설계이며 SmartBIG의 확인된 노드명이나 API 명세를 뜻하지 않습니다.

| 순서 | 연결할 작업 | 입력 → 출력 |
|---|---|---|
| 1 | 데이터 수집·검사 | 센서 CSV 또는 DB → 키·시각·필수 열·품질 확인 |
| 2 | 전처리·신호처리 | 관측 기록 → 정제 기록·추세·결측 및 품질 표시 |
| 3 | 특징 생성·모델 추론 | 현재까지의 관측 → 특징·이상점수·모델 버전 |
| 4 | 위험도·우선순위 산정 | 이상점수·검증된 운영 기준 → 위험 수준·확인 순서 |
| 5 | 결과 저장·대시보드 | 결과 → 원본/추세·위험도·품질·시각화 이력 |
| 6 | 관리자 알림 | 검증된 알림 조건 → 통지·중복 억제·확인/해제 이력 |

연계 전에는 SmartBIG의 데이터 연결 방식과 Python 또는 모델 API 실행 방식, 결과 저장 경로를 기업과 확인해야 합니다. 실시간 수집에서는 측정 시각과 수신 시각을 구분하고, 늦게 들어온 데이터의 재집계·알림 갱신 기준을 추가합니다. 데이터가 없을 때는 정상으로 표시하지 않습니다.

챗봇은 선택 기능으로, 향후 저장된 분석 결과와 처리 근거를 조회·설명하는 방식으로 검토합니다. 상세 기술 조건은 [파이프라인 및 서비스 연계 안내](docs/pipeline_guide.md)에 정리했습니다.

## 8. 재실행·검증

Python 3.12 환경에서 검증했습니다. 원본 5개를 개인 환경의 `HAN_JEONGWON/data/raw/`에 넣습니다.

```bash
cd HAN_JEONGWON
python -m pip install -r requirements.txt
python preprocess.py --input-dir data/raw --output-dir results_private
python verify_outputs.py --output-dir results_private
```

파이프라인 검사 15개와 저장 결과 재계산 검사 69개가 통과했습니다. 검사 범위와 한계는 [검증 기록](docs/validation.md)에 있습니다.

전처리 검증 후 신호처리를 실행합니다. 신호처리는 정제된 1분 통합표와 시간 분할 정보를 함께 사용합니다.

```bash
python -m pip install -r biosignal_processing/requirements.txt
python biosignal_processing/process_signals.py --input-dir results_private --output-dir biosignal_processing/results_private
python -m unittest discover -s biosignal_processing -p test_signals.py -v
```

신호처리 v2의 회귀 검사·실행 검사·저장 결과 독립 재계산 기록은 [실행 결과](biosignal_processing/RESULTS.md)와 [검증 기록](biosignal_processing/quality/independent_validation.json)에서 확인합니다. 이 검증은 처리 기준 준수 여부를 확인한 것으로, 모델 탐지 성능이나 임상 정확도 검증을 뜻하지 않습니다.

## 9. 단계별 결과 파일 확인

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

신호처리 결과는 별도 `biosignal_processing/results_private/` 아래에 생성됩니다.

| 생성 경로 | 용도 |
|---|---|
| `signals/*.csv.gz` | 원본·필터·초기 추정·품질 및 변화 표시 |
| `features/*_15min.csv` | 채널·단위별 15분 신호 특징 |
| `model_inputs/` | train 기준 변환을 적용한 탐색용 분할 입력 |
| `quality/label_audit.csv` | 판정 자료의 시점·출처·학습 승인 여부 감사 |

## 10. 상세 문서·코드 찾아보기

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

