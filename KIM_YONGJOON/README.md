# 김용준 — 센서 데이터 EDA 및 1차 전처리

> **2026-10-30 업데이트:** [MA·시계열 신호처리 v3](signal_processing_v3/README.md)에 시간축·길이 정렬, 전후 그래프, 모델 입력과 검증 결과를 추가했습니다. 아래는 기존 v2 기록입니다. 최신 모델링 일정은 데이터 확보·정의 확인 이후이며, 11/13 논문 투고 형태의 중간보고를 준비합니다.

분석 기준일: **2026-10-26** · 팀 공유 정리: **2026-10-27**

제공받은 샘플 5개 파일을 대상으로 데이터 구조를 확인하고, 게이트웨이 로그와 모션 데이터를 중심으로 EDA와 전처리 방법을 비교했습니다. 7주차 보고서의 구조·분포·시간 흐름·전처리 비교 피드백을 반영한 개인 작업 기록입니다.

**현재 기본안은 형식을 통일하고 관측값·0·결측·통계적 이상 후보를 보존하는 `preserve_flags`입니다.** 짧은 결측 보간은 별도 비교 실험으로 남겼으며, 실제 0과 국소 극값의 복원 오차를 확인해 기본 처리로 채택하지 않았습니다.

## 지금까지 진행한 내용

| 작업 | 수행 내용 | 결과 |
|---|---|---|
| 데이터 명세 | 5개 파일 안의 9개 표, 69개 원본 컬럼 정의 | 자료형·단위·의미와 미확인 항목 구분 |
| 파일 형식 정리 | CSV 구분자·헤더와 Excel 제목·안내문 분리 | 잘린 게이트웨이 1행 격리, 원본 행 번호 추적 |
| EDA | 기초통계·결측·분포·시간 간격·연결·라벨 점검 | 집계표와 그래프 10개 생성 |
| 전처리 비교 | 보존, 전체 결측 삭제, 필수 컬럼 완전행, 조건부 보간 | 보존율·결측률·분포·후보 보존 수 비교 |
| 보간 재검토 | 재실·이탈·자세 조건 강화, 관측값 가림 실험 3회 | 보간 1,259 → 997행, 기본 채택 보류 |
| 실행 검증 | 로컬과 실제 Colab 실행 및 저장본 재확인 | 코드 셀 13개 오류 0, 테스트 16개, 보존 검사 17개 통과 |

전체 상세 내용은 [분석 보고서](docs/analysis_report.md), 실행 증거는 [검증 기록](docs/validation.md)에 정리했습니다.

## 핵심 결과와 판단

- 정상 폭 데이터는 게이트웨이 **181,631행**, 모션 **182,000행**입니다. 게이트웨이는 헤더가 없고 세미콜론으로, 모션은 탭으로 구분되어 있었습니다.
- 전체 컬럼에 `dropna()`를 적용하면 게이트웨이는 **3,344행**, 모션은 **0행**만 남습니다. 비어 있는 선택 메모 때문에 유효 관측도 사라져 기본 처리로 사용하지 않았습니다.
- 보간 조건을 강화하면서 부재 상태 255행, 이탈 상태 1행, 미등록 자세 6행을 제외했습니다. 실험 보간 997행에서 움직임지수 결측률은 **8.2253% → 7.6775%**로 줄었습니다.
- 관측값 가림 실험에서 선형 보간 MAE는 **0.1305~0.1415**, 직전 값 유지는 **0.1479~0.1584**였습니다. 그러나 선형 보간은 실제 0인 평가 값을 대부분 양수로 복원했고 국소 극값 오차도 컸습니다. 결측률 감소만으로 적절한 전처리라고 판단하지 않았습니다.
- 같은 시각의 중복 중 내용이 충돌하는 그룹은 게이트웨이 **1,432개**, 모션 **1,506개**입니다. 임의로 마지막 행을 선택하지 않고 원본을 보존하며, 중복 모션 시각의 연결을 차단했습니다.
- 모션은 장비번호가 없어 환자+시각으로 잠정 연결했습니다. 연결된 **179,613행**은 같은 시각이었지만, 과거 장비 배정의 정확성을 보증하지는 않습니다.

게이트웨이 c05/c06/c08의 측정량·단위, 숫자 자세 코드, 시간대, 장비 배정 이력과 판정 구간의 의미는 확인이 필요합니다. 통계적 후보를 오류나 실제 임상 위험으로 확정하지 않았습니다.

## 자료 구성

| 자료 | 위치 |
|---|---|
| 데이터 명세서 | [Markdown](docs/data_dictionary.md), [CSV](docs/data_dictionary.csv) |
| 실행 노트북 | [02_sensor_eda_review_v2.ipynb](02_sensor_eda_review_v2.ipynb) |
| 전처리·시각화·검증 코드 | [preprocess.py](preprocess.py), [plots.py](plots.py), [quality_review.py](quality_review.py) |
| 전체 분석 실행 | [run_analysis.py](run_analysis.py) |
| 분석 결과와 미팅 질문 | [analysis_report.md](docs/analysis_report.md) |
| 처리 방법 비교 | [method_comparison.csv](sample_results/summary/method_comparison.csv) |
| 보간 복원 실험 | [mask_validation_metrics.csv](sample_results/summary/mask_validation_metrics.csv) |
| 변경 이유별 행·셀 수 | [change_summary.csv](sample_results/summary/change_summary.csv) |
| 나머지 집계표·그래프 | [summary](sample_results/summary), [figures](sample_results/figures) |
| 모델링 계획·추가 검토 양식 | [modeling_plan.md](docs/modeling_plan.md), [my_review.md](docs/my_review.md) |

## 주요 그래프

![방법별 행 보존율](sample_results/figures/06_method_retention.png)

전체 컬럼 결측 삭제에서 사라지는 관측의 규모를 비교했습니다.

![모션 분포 및 통계적 후보 보존](sample_results/figures/10_distribution_and_candidate_preservation.png)

분포와 후보 행 수가 비슷하더라도 실제 결측값 복원이 정확하다는 의미는 아닙니다. 보간 오차 표와 함께 해석합니다.

## Colab에서 실행

1. 위 `.ipynb` 파일을 다운로드하고 [Google Colab](https://colab.research.google.com/)의 **노트 업로드**로 엽니다.
2. CPU 런타임에서 위에서부터 실행합니다. 코드 모듈은 노트북 안에 포함되어 있습니다.
3. 업로드 셀에서 팀에 제공된 원본 CSV 3개와 Excel 2개를 선택합니다. 파일명은 아래와 같이 유지합니다. 같은 5개 파일을 담은 ZIP도 가능합니다.
4. 표와 그래프, 보간 가림 실험 결과를 읽고 `MY_DECISIONS`에 추가 판단을 적습니다.
5. 결과는 파일 패널의 `/content/sensor_eda/eda_results_private_v2.zip`에서 내려받습니다. 런타임이 종료되면 입력·결과 임시 파일을 다시 준비해야 할 수 있습니다.

```text
raw_gateway_log_20260601_20260613.csv
raw_motion_20260613.csv
raw_equipment_log_2026q2.csv
raw_patient_device_list_20260613.xlsx
raw_legacy_risk_assessment.xlsx
```

## 로컬에서 실행

저장소 루트에서 다음 순서로 실행합니다. 원본 5개는 개인 환경의 `KIM_YONGJOON/data/raw/`에 넣습니다.

```bash
cd KIM_YONGJOON
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_analysis.py --data-dir data/raw --output-dir results_private
```

Python 3.10 이상을 사용합니다. 설정을 바꾸려면 `--config config_example.json`을 추가합니다. 시간대·120초 보간 조건·60초 연결 허용치는 기업 확정 규격이 아닌 비교용 가정입니다.

`results_private/cleaned/`는 보존형 기본 결과, `experiments/`는 보간·잠정 연결 결과, `audit/`는 행별 변경과 제외 이유, `summary/`와 `figures/`는 집계와 그래프입니다. `changed_rows`는 이유별로 중복될 수 있고 날짜 표현 통일도 포함하므로 센서값 대체 수와 구분합니다.

## 공유 범위

이 폴더에는 실행 코드, 출력이 제거된 노트북, 문서, 집계표, 식별자를 표시하지 않은 그래프를 담았습니다. 원본 CSV/Excel, 환자·장비 식별자를 포함한 정규화 표, 행별 감사 기록, 실행 결과 ZIP과 개인 실행 노트북은 포함하지 않았습니다. 재실행 때 생성되는 상세 결과는 개인 환경에서 검토합니다. 테스트의 식별자는 코드 안에서 만든 가상 예시입니다.

## 회의 피드백 반영 계획

모델링은 데이터 확보와 입력·정답의 의미 확인 이후 진행할 예정입니다. 11/13 논문 투고 형태의 중간보고에 맞춰 MA와 신호처리 전후 비교·검증을 정리합니다. 세부 입력 구조와 검증 방식은 [모델링 계획](docs/modeling_plan.md)에 정리했습니다.
