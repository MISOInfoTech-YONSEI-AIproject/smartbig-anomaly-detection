# 한정원 — 시계열 데이터 전처리 및 생체신호 관련 신호처리

## 새로 추가한 모델링

[**공통 전처리 기반 움직임 이상 패턴 모델링 · 코드·비교 결과·그래프**](motion_anomaly_modeling/README.md)

주연님의 공통 전처리 배열과 공유 평가 쌍을 사용해 규칙·LOF·Isolation Forest·PCA·1D CNN·Hugging Face PatchTST를 17회 비교했습니다. 검증 AP 기준 후보는 LOF(이웃 20개)입니다. 실제 임상 위험 성능이 아닌 통제된 움직임 변형의 구분 결과이며, 아래의 기존 개인 전처리 결과와 입력 기준을 구분했습니다.

---


기업에서 제공한 원본 센서·장비 데이터 5개를 대상으로 **원본 구조 파악 → 형식·결측·중복·충돌 정제 → 환자·시간 정렬 → 생체신호 관련 시계열 신호처리 → 전후 결과와 처리 검증**을 수행했습니다.

이번 페이지는 전처리와 신호처리까지의 과정을 순서대로 설명합니다. 심박·호흡 관련 자료라는 설명을 바탕으로 공통 시계열 처리를 수행했으며, 게이트웨이 채널별 심박·호흡 대응과 단위는 기업 확인 전까지 확정하지 않았습니다.

| 읽는 순서 | 확인할 내용 |
|---|---|
| 1. 원본 구조 파악 | 파일 형식·열·관측 범위와 처리 전 문제 |
| 2. 데이터 정제 | 결측·중복·충돌 처리 기준과 전후 결과 |
| 3. 환자·시간 정렬 | 시간 통일·복합키 연결·1분 통합표 |
| 4. 신호처리 | 원본 보존·후향 중앙값·EWMA·과거 기준선과 그래프 |
| 5. 재실행·결과 검증 | 실행 순서·검사 범위·결과 파일 |
| 6. 상세 자료 | 처리 과정·판단 근거·코드 링크 |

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

![센서 기록 정제 전후와 제외·격리 내역](figures/04_preprocessing_before_after.svg)

위 영역은 읽은 행과 정제 후 행을 동일한 축에서 비교합니다. 아래 영역은 전체 행 수에 비해 작게 보이는 **동등 중복 제외·충돌 격리 건수만 다른 축으로 확대**했습니다. 비율의 분모는 각각의 센서에서 읽은 행 수입니다.

**읽은 행 = 정제 후 행 + 동등 중복 초과 제외 행 + 충돌 격리 행**이며, 세 결과는 이 집계에서 겹치지 않습니다. 동등 중복은 같은 값의 초과 행만 제외하고, 값이 다른 충돌은 참값을 선택할 근거가 없어 해당 센서·시각의 기록을 격리했습니다. 보존 비율이 높다는 것을 임상 정확도가 높다는 의미로 해석하지 않습니다.

장비 이벤트 2,559행은 같은 시각에 여러 작업이 존재할 수 있어 보존하고 검토 표시를 했습니다. 자세한 처리 근거는 [전처리 과정](docs/preprocessing_process.md), 수치는 [센서 처리 집계 CSV](sample_results/summary/sensor_row_processing.csv)에 있습니다.

### 결측·미확인 정보의 처리

기초 정제 단계에서는 원시 측정값을 보간하거나 평활화하지 않았습니다. 이후 4단계 신호처리는 원본을 유지한 별도 파생 결과로 생성합니다. 빈값과 실제 0을 구별하고, 해석할 수 없는 단위·코드는 미확정 상태로 남겼습니다. 아래 비율은 각 정제 센서 표를 분모로 계산한 품질 현황입니다. 항목끼리 겹칠 수 있어 합산하지 않습니다.

![정제 후 결측·미확정 정보와 처리 방침](figures/05_quality_context.svg)

각 항목에 **건수 / 해당 센서의 정제 전체 행 수 / 비율 / 처리 방침**을 함께 표시했습니다. 움직임 빈칸은 실제 0과 구분해 보존하고, 자세 미매핑은 원문을 유지하며 기업 코드 정의를 확인할 항목으로 남겼습니다. 보고 단위가 없으면 누락 표시를 유지합니다.

막대의 배경 부분은 해당 항목의 표시가 없는 기록이며, 모든 의미가 확인됐거나 정상인 기록이라는 뜻은 아닙니다. 세 항목은 서로 겹칠 수 있고 분모도 센서별로 다르므로 합산해 전체 오류율을 만들지 않습니다.

수치·출처·검사 범위는 [그래프 근거](visualization/preprocessing_chart_data.json)에 남겼습니다. [재생성 코드](visualization/render_preprocessing_charts.py)는 개인 환경에서 다음과 같이 실행합니다. 추가 시각화 패키지는 pandas와 reportlab입니다.

```bash
python visualization/render_preprocessing_charts.py --source-dir sample_results/summary --output-dir figures_private
```

한국어 글꼴은 Windows의 맑은 고딕을 기본으로 사용하며, 다른 환경에서는 `--font-path`로 한국어 TrueType 글꼴을 지정합니다. 원본 상세 행을 읽지 않고 공유된 집계 CSV만 시각화합니다.

Gateway 헤더가 없어 수치 채널 의미를 임의 확정하지 않았습니다. 숫자 자세·성별 코드와 부동시간 단위도 기업 확인이 필요합니다. [품질 현황 CSV](sample_results/summary/data_quality_indicators.csv)와 [데이터 명세](data_dictionary.md)를 함께 확인합니다.

## 3. 환자·시간 정렬과 시계열 통합

여러 날짜 표현을 파싱해 시간 형식을 통일하고, KST 표기를 근거로 `Asia/Seoul`을 적용했습니다. 월/일 순서와 시간대는 사용한 가정을 기록하고 기업 확인 항목으로 남겼습니다. 환자별로 시간순 정렬한 뒤 센서가 같은 시각에 수집됐는지 확인했습니다.

장비번호가 여러 환자에게 등장하므로 장비번호만으로 연결하지 않고 환자·장비 복합키를 사용했습니다. 입원일 이전 기록은 날짜를 이동시키지 않고 품질 표시를 남겼습니다.

두 센서에서 실제로 나타난 시간키의 합집합으로 **환자·시각 통합표 180,000행**을 구성했습니다. 이는 관측 시간키를 맞춘 결과이며, 비어 있는 며칠을 새로 생성하거나 정상값으로 채운 결과가 아닙니다. 충돌이 있었던 시각도 표시해 이후 신호처리에서 상태를 구분할 수 있도록 했습니다.

| 처리 전 | 시간 정렬 후 |
|---|---|
| 파일마다 시간·날짜 표현이 다름 | 표준 시각과 환자 기준으로 정렬 |
| 두 센서 기록이 각각 존재 | 같은 환자·실제 시각의 통합표 생성 |
| 일부 센서 값이 없거나 충돌함 | 결측·충돌 표시를 유지한 채 통합 |
| 장비번호 공유·입원일 불일치 | 복합키와 품질 표시로 구분 |

결과는 개인 실행 폴더의 `features/patient_sensor_1min.csv`에서 확인합니다. 상세 기준은 [전처리 과정](docs/preprocessing_process.md)에 있습니다.

## 4. 생체신호 관련 시계열 신호처리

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

### 보완 그래프 1. 원본·추세·잔차 비교

![원본·필터 추세 및 잔차](biosignal_processing/examples/01_signal_detail.svg)

같은 구간의 원본, 엄격 필터, 초기 추정 포함 추세, 과거 기준선을 겹쳐 보고, 아래 패널에서 **잔차(원본 - 초기 추정 포함 추세)**를 확인합니다. 잔차가 커진 위치는 처리 결과와 원본이 크게 다른 곳이며, 측정 오류나 환자 이상이 확정된 위치는 아닙니다. 채널1은 큰 원본 값도 잘라내지 않고 전체 범위로 표시했습니다. 채널별 세로축 범위는 다르며, 각 패널은 서로 다른 관측 구간일 수 있습니다.

### 보완 그래프 2. 시작 구간 확대

![시작 구간의 초기 추정과 엄격 출력](biosignal_processing/examples/03_startup_zoom.svg)

위와 동일한 예시의 첫 12개 표본을 확대했습니다. 황색 배경과 원형 표식은 준비 표본이 부족한 초기 추정입니다. 엄격 경로의 선이 시작되기 전은 **출력이 없는 상태이며 0이 아닙니다.** 전체 범위에서 작게 보이던 필터 초기 차이를 확인할 수 있습니다.

### 보완 그래프 3. 채널별 출력 상태

![채널별 처리 출력의 가용 상태](biosignal_processing/examples/02_output_availability.svg)

채널별 통합표 180,000행을 **엄격 출력 / 초기 추정만 있음 / 미출력**으로 나눴습니다. 세 구분은 겹치지 않고 합계가 전체 행 수와 일치합니다. 미출력은 결측·충돌·품질 부적합·채널2의 보고 단위 누락 등으로 계산하지 않은 시각입니다. 초기 추정이 많다고 정확도가 높다는 의미는 아닙니다.

이 예시 그래프는 기존에 사용한 유효 연속 구간을 다시 시각화한 것입니다. 결측이나 단절이 발생하는 장면을 보여주는 예시는 아니며, 그 처리 여부는 [검증 기록](biosignal_processing/quality/independent_validation.json)에서 확인합니다. 그래프 수치·출처 해시·계산 검사는 [시각화 근거](biosignal_processing/examples/graph_data.json)에, 재생성 방법은 [그래프 안내](biosignal_processing/examples/GRAPH_GUIDE.md)에 있습니다.

### 필터를 선택한 이유와 결과 해석

- **후향 중앙값:** 현재와 과거의 유효 관측으로 국소적인 튐의 영향을 줄이기 위해 사용했습니다. 초기 창 길이는 3표본입니다.
- **EWMA:** 최근 관측에 더 큰 가중치를 주어 변화 추세를 보기 위해 사용했습니다. 가중치 0.3은 초기 실험 설정입니다.
- **과거 기준선:** 현재보다 앞선 관측만으로 비교 기준을 만들고 현재 편차·변화량·잔차를 함께 확인합니다.
- **상태 초기화:** 결측·충돌·품질 부적합·장비/단위 변경·시간 단절과 시간 분할 경계를 넘어 추세가 이어지지 않게 합니다.
- **원본 병행:** 평활화가 실제 급변을 완화할 수 있으므로 원본과 처리 결과를 함께 보존합니다. IQR 급변·평탄 표시는 검토 후보이며 오류나 환자 위험을 확정한 값이 아닙니다.

엄격 경로는 연속 유효 표본이 충분할 때 출력하고, 초기 추정 경로는 준비 표본 부족을 표시하며 시작합니다. 초기 출력이 늘어난 것을 정확도 향상으로 해석하지 않습니다. 두 경로 모두 결측을 보간하거나 이전 값으로 채우지 않습니다.

15분 요약은 원본·추세의 통계, 변화량·잔차·관측률 등을 확인하는 초기 집계 단위입니다. 최적 구간으로 검증된 값은 아니며 실제 사건의 지속시간과 요구되는 확인 주기에 맞춰 조정해야 합니다. 서로 다른 단위는 같은 신호로 섞지 않습니다.

## 5. 재실행·결과 확인과 검증

원본 5개를 개인 환경의 `HAN_JEONGWON/data/raw/`에 넣고 기초 전처리를 먼저 실행합니다.

```bash
cd HAN_JEONGWON
python -m pip install -r requirements.txt
python preprocess.py --input-dir data/raw --output-dir results_private
python verify_outputs.py --output-dir results_private
python -m pip install -r biosignal_processing/requirements.txt
python biosignal_processing/process_signals.py --input-dir results_private --output-dir biosignal_processing/results_private
python -m unittest discover -s biosignal_processing -p test_signals.py -v
```

신호처리에는 정제된 1분 통합표와 `ml/split_manifest.csv`가 전달됩니다. 분할 정보는 평가 경계 사이에 과거 상태가 섞이지 않도록 처리 시작부터 사용합니다.

| 실행 결과 위치 | 확인할 내용 |
|---|---|
| `results_private/clean/` | 개별 파일의 정제 결과 |
| `results_private/features/patient_sensor_1min.csv` | 환자·실제 시각 통합표와 결측·충돌 표시 |
| `results_private/quality/row_audit.csv` | 원본 행별 제외·격리·검토 사유 |
| `biosignal_processing/results_private/signals/*.csv.gz` | 원본·엄격 필터·초기 추정·품질 및 변화 표시 |
| `biosignal_processing/results_private/features/*_15min.csv` | 채널·단위별 구간 요약 |
| `biosignal_processing/results_private/quality/` | 실행 집계와 처리 검사 |
| `biosignal_processing/results_private/examples/` | 처리 예시와 그래프용 자료 |

기초 전처리의 파이프라인 검사 15개와 저장 결과 재계산 69개, 신호처리 v2의 회귀 검사 18개·실행 검사 38개·저장 결과 독립 재계산 59개가 통과했습니다. 원본 보존·결측 비보간·미래 정보 미사용·경계 초기화 등을 확인한 결과이며, 탐지 모델이나 임상 정확도 검증을 뜻하지 않습니다.

자세한 검증 범위: [기초 전처리 검증](docs/validation.md), [신호처리 실행 결과](biosignal_processing/RESULTS.md), [신호처리 독립 재계산](biosignal_processing/quality/independent_validation.json).

원본과 환자별 상세 표는 개인 환경에 보관하며, 저장소에는 코드·설명·집계·검증 기록과 기존 처리 그래프를 제공합니다.

## 6. 상세 자료·코드

| 자료 | 위치 |
|---|---|
| 전체 전처리 과정·단계별 결과 | [전처리 과정](docs/preprocessing_process.md) |
| 처리 기준·어려웠던 점·남은 제약 | [판단 기록](docs/preprocessing_decisions.md) |
| 열·단위·코드·결측 의미 | [데이터 명세](data_dictionary.md) |
| 정제 데이터 품질 | [품질 보고서](quality_report.md) |
| 전처리부터 신호처리까지 사용 안내 | [상세 안내서](docs/pipeline_guide.md) |
| 전처리·검증 코드 | [preprocess.py](preprocess.py), [verify_outputs.py](verify_outputs.py) |
| 기초 설정·패키지 | [config.json](config.json), [requirements.txt](requirements.txt) |
| 신호처리 방법·결과 | [처리 안내](biosignal_processing/README.md), [실행 결과](biosignal_processing/RESULTS.md) |
| 신호처리 코드·설정 | [처리 코드](biosignal_processing/process_signals.py), [설정](biosignal_processing/config.json) |
| 정제 단계의 그래프 수치 | [chart_data.json](visualization/chart_data.json) |
| 공유 파일 체크섬 | [code_manifest.json](code_manifest.json) |





