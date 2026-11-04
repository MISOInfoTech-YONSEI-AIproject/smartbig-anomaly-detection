# 실행 안내 — 신호처리 v3 / EDA v2

전체 결과와 전후 그림은 [README](../README.md), 분석 근거는 [신호처리 보고서](signal_processing_report.md), 실제 실행 확인 범위는 [검증 기록](validation.md)에 정리했습니다.

## 어떤 노트북을 실행하나?

| 목적 | 노트북 |
|---|---|
| MA·시계열 신호처리·모델 입력 생성 | [03_signal_processing_colab_v3.ipynb](../notebooks/03_signal_processing_colab_v3.ipynb) |
| 파일 구조·기초 EDA·보간 방법 비교 재현 | [02_sensor_eda_review_v2.ipynb](../notebooks/02_sensor_eda_review_v2.ipynb) |

두 노트북은 서로 다른 분석입니다. v2의 보간 실험은 v3 기본 입력에 적용되지 않습니다. 노트북 안의 코드 사본은 파일 하나만으로 Colab에서 실행하기 위해 유지하며, 함수 원본은 저장소의 Python 파일입니다.

## Google Colab

1. 사용할 노트북을 내려받아 [Colab](https://colab.research.google.com/)의 **노트 업로드**로 엽니다.
2. CPU에서 위부터 실행하고 업로드 셀에 아래 CSV 3개·Excel 2개 또는 이를 담은 ZIP을 넣습니다. GitHub 인증은 필요하지 않습니다.
3. 비교표·그림·검사 결과를 읽고 `MY_DECISIONS`에 판단을 기록합니다.
4. 마지막 셀에서 만든 결과 ZIP을 파일 패널에서 내려받습니다. 상세 결과는 개인 검토용입니다.

결과 ZIP은 **마지막 셀에 출력되는 저장 위치**에서 찾습니다. 로컬 실행 또는 작업 폴더 설정에 따라 위치가 달라질 수 있습니다.

## 원본 파일

```text
raw_gateway_log_20260601_20260613.csv
raw_motion_20260613.csv
raw_equipment_log_2026q2.csv
raw_patient_device_list_20260613.xlsx
raw_legacy_risk_assessment.xlsx
```

파일 이름을 유지합니다. 로컬에서는 `KIM_YONGJOON/data/raw/`에 넣습니다. 원본은 수정하지 않고 결과를 별도 폴더에 저장합니다.

## 로컬 실행

Python 3.10 이상을 사용하며, 아래 명령은 저장소의 `KIM_YONGJOON/` 폴더에서 실행합니다. 두 분석의 패키지는 **루트의 requirements.txt 한 곳**에서 관리합니다.

```bash
python -m pip install -r requirements.txt
```

### 신호처리 v3

```bash
python -m unittest discover -s signal_processing_v3/tests -v
python signal_processing_v3/pipeline.py --data-dir data/raw --output-dir signal_processing_v3/results_private
python signal_processing_v3/verify_outputs.py signal_processing_v3/results_private
```

`signals/`에 처리 전후 신호, `model_input/`에 모델 입력, `audit/`에 행별 처리 이유, `summary/`·`figures/`에 집계·그림이 생성됩니다. 설정은 `signal_processing_v3/config.json`에서 확인합니다.

### EDA·보간 비교 v2

```bash
python -m unittest discover -s tests -v
python run_analysis.py --data-dir data/raw --output-dir results_private
```

설정을 바꾸려면 `--config config_example.json`을 추가합니다. `cleaned/`는 보존형 결과, `experiments/`는 보간·잠정 연결 실험, `audit/`는 변경·제외 이유입니다.

## 폴더와 공통 코드

| 위치 | 역할 |
|---|---|
| docs/ | 데이터 정의·보고서·모델 입력·실행·검증·근거 문서 |
| notebooks/ | Colab에서 단독 실행할 수 있는 v2·v3 노트북 |
| sample_results/eda_v2/ | EDA·보간 실험 집계 및 그림 |
| sample_results/signal_v3/ | MA·신호처리·모델 입력 집계 및 그림 |
| preprocess.py | 두 분석이 공통으로 사용하는 원본 읽기·형식 정리 및 v2 전처리 |
| run_analysis.py, plots.py, quality_review.py, tests/ | v2 실행·시각화·보간 검토·검사 |
| signal_processing_v3/ | v3 시간축·필터·입력 생성·검증 코드 |

저장소의 `sample_results/`는 공유용 집계이며, 재실행 결과는 지정한 개인 결과 폴더에 생성됩니다. 같은 이름의 그래프·표라도 v2와 v3의 분석 대상과 처리 단계가 다르므로 버전별로 구분합니다.

데이터 명세서의 Markdown은 읽기용, CSV는 프로그램으로 읽기 위한 표이므로 두 형식을 유지합니다. 전체 보고서의 HTML 복사본은 GitHub에서 제외하고 Markdown을 기준으로 관리합니다. 개인 발표 준비 자료와 검토 기록은 공유 폴더에 넣지 않습니다.

## v3.1 추가 결과

기본 설정은 `duplicate_policy: field_mask`, `reject_conflicted_windows: false`입니다. 이전 기준은 별도 JSON에 `{"duplicate_policy":"row_mask","reject_conflicted_windows":true}`를 저장하고 `--config`로 넘깁니다. 비교 결과가 덮어써지지 않도록 `--output-dir`은 다른 폴더로 지정하세요.

전체 실행 시 항목별 충돌 감사, 3가지 창 보존 정책 비교, 특징 가용률, 학습 입력 기준 특징 비교안, 환자 중복 집계가 함께 만들어집니다. `quality_audit.py 결과폴더`로 저장 입력의 집계를 재생성할 수도 있습니다. 원본과 상세 결과는 계속 개인 환경에서만 보관합니다.

## v3.2 추가 결과

측정 기간 기본값은 `2026-06`이며 모션 측정일시·게이트웨이 c04에 적용합니다. 현재 샘플에서는 이전 해석과 달라진 날짜가 없습니다. 다른 달의 자료는 `measurement_period`를 변경한 별도 설정으로 실행하고 결과를 다른 폴더에 저장하세요.

`summary/`에는 `measurement_date_summary.csv`, `window_length_comparison.csv`, `window_length_decision.json`, `real_signal_preservation.csv`, `filter_startup_status.csv`, `label_readiness.csv`가 추가됩니다. 상세 날짜·정답 검토 기록은 개인 `audit/`에 저장합니다. 12번 그림은 길이 비교, 13번은 실제 변화량 비교, 14번은 15시점 확대입니다. [해석 안내](quality_evidence.md)
