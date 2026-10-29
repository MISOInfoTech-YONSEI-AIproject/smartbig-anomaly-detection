# 엄태경 — 센서 데이터 분석 및 전처리 방법 비교

기업 제공 원본 5개 파일을 읽어 **구조 확인 → 데이터 명세 → 결측·중복·분포·시간 EDA → 처리 기준 수립 → 보존·삭제·보간 비교 → 복원 오차 검토**를 수행했습니다.

2주차 산출물인 데이터 명세서·탐색 결과·입력 코드·전처리 계획을 작성하고, 추가 요청에 따라 전처리 방법 비교 실험을 확장했습니다. **기본안은 원본 관측값을 보존하고 문제·가정·확인 상태를 표시하는 것입니다.** 삭제와 보간은 별도 비교 사본에 적용했고 자동 채택하지 않았습니다.

## 수행 내용

|작업|방법|결과|
|---|---|---|
|파일 구조 확인|구분자·헤더·Excel 시트·안내문 구분|5개 파일의 9개 표 분석|
|데이터 명세|69개 원본 항목의 위치·자료형·의미·단위·확인 상태 기록|공식 미확정 항목과 해석 후보 구분|
|EDA|결측·중복·후보값 차이·분포·간격·연결·라벨 검토|기본 그래프 10개와 설명|
|원본 보존|원문과 분석용 숫자·시간 후보를 별도 열로 저장|379,549행 보존|
|방법 비교|보존·두 가지 삭제 기준·짧은 선형 보간·과거 값 유지|비교표와 추가 그래프 5개|
|보간 평가|관측값 1개/연속 2개 가림을 각각 3회 반복|전체·0·국소 극값 복원 오차 확인|
|MariaDB 코드|테이블 생성·입력·조회·직렬화 검증|Colab에서는 사전 검증만 수행|
|검증|원본·해석 상태·경계 조건 검사|기본 EDA Colab 확인, 추가 비교 로컬 확인|

## 주요 결과

### 데이터의 의미를 먼저 구분

게이트웨이 181,631행, 모션 182,000행을 읽었습니다. 게이트웨이는 헤더가 없어 `c01~c11`을 원본 열의 위치 이름으로 사용합니다. `c05/c06/c08`의 공식 측정량·단위, `c07`이 어느 수치의 단위인지, 일부 시각과 코드의 의미는 기업 확인이 필요합니다. 수치 크기만으로 심박·호흡이나 임상 위험을 확정하지 않았습니다.

[데이터 명세](docs/data_dictionary.md) · [해석 구분 방법](docs/interpretation_status.md) · [가정 등록부](docs/assumption_register.csv)

### 삭제와 보간은 다른 변화를 만듦

|모션 처리 방법|남은 행|움직임지수가 없는 행|추정값으로 채운 행|
|---|---:|---:|---:|
|보존|182,000|14,970|0|
|모든 원본 빈칸 행 삭제|0|정의 불가|0|
|필수 후보 항목이 없는 행 삭제|167,030|0|0|
|짧은 선형 보간|182,000|14,899|71|
|제한된 과거 값 유지|182,000|14,410|560|

![방법별 행 보존율](sample_results/figures/11_method_retention.png)

선택 메모까지 빈칸 삭제 기준에 포함하면 유효한 센서 관측도 사라질 수 있습니다. 게이트웨이는 모든 원본 빈칸 삭제 시 120,743행, 필수 수치 기준 삭제 시 166,695행이 남았습니다. 삭제 후 결측이 0인 것은 누락값을 복원한 결과가 아닙니다.

### 짧은 구간의 보간도 오차가 있음

보간은 모션 움직임지수의 실제 빈칸만 대상으로 했습니다. 같은 환자·동일 자세 원문 표기·재실/이탈 후보·중복 없는 연속 60초 관측·날짜 해석 조건·부동시간 리셋 차단을 적용했습니다. 선형 보간의 앞뒤 관측 간 최대 180초, 과거 값 유지의 최대 120초는 비교 가정이며 기업 확정 규격이 아닙니다. 단위·측정량이 미확정인 게이트웨이에는 보간하지 않았습니다.

|가림 실험 방법|전체 MAE 범위|
|---|---:|
|선형 보간|0.1288~0.1462|
|과거 값 유지|0.1458~0.1662|

![보간 복원 오차](sample_results/figures/14_mask_reconstruction_error.png)

1개 가림은 반복당 400개 수치, 2개 가림은 반복당 113개 사례·226개 수치를 평가했습니다. 반복 간 같은 관측이 재사용될 수 있으며 위 범위는 신뢰구간이 아닙니다. 선형 보간의 전체 평균 오차는 더 작았지만 실제 0을 양수로 추정하는 문제가 나타났습니다. 가리지 않은 실측값과 0은 보존했습니다. 결측 감소만으로 기본 보간을 채택하지 않았습니다.

선형 보간은 미래 관측을 사용하므로 사후 비교용입니다. 과거 값 유지도 실제 수신 시각과 중복 확정 시점을 포함한 운영 검증은 추가로 필요합니다. [상세 비교 보고서](docs/comparison_report.md)와 [복원 오차 CSV](sample_results/summary/mask_validation_metrics.csv)를 함께 읽습니다.

## 자료 구성

|자료|바로가기|
|---|---|
|데이터 명세서|[설명](docs/data_dictionary.md), [CSV](docs/data_dictionary.csv)|
|기본 EDA와 그래프 해설|[분석 보고서](docs/analysis_report.md)|
|기본 단계 전처리 계획|[계획](docs/preprocessing_plan.md)|
|위험 대상·라벨 확인|[검토](docs/target_and_label_review.md)|
|삭제·보간 방법과 판단 이유|[비교 보고서](docs/comparison_report.md), [로컬 열람용 HTML](docs/comparison_report.html)|
|기본 분석 노트북|[00_sensor_eda.ipynb](00_sensor_eda.ipynb)|
|EDA + 비교 실험 노트북|[01_sensor_eda_and_comparison.ipynb](01_sensor_eda_and_comparison.ipynb)|
|분석·비교·실행 코드|[analyze.py](analyze.py), [compare_methods.py](compare_methods.py), [run_analysis.py](run_analysis.py)|
|MariaDB 입력·조회|[안내](database/README.md), [입력](database/import_data.py), [스키마](database/schema.sql), [조회](database/query_examples.sql)|
|방법별 수치·분포|[비교표](sample_results/summary/method_comparison.csv), [분포](sample_results/summary/distribution_comparison.csv)|
|가정·열 추적|[가정](docs/assumption_register.json), [열 추적](docs/column_lineage.csv)|
|집계·그래프|[집계표](sample_results/summary), [그래프 15개](sample_results/figures)|
|검증 범위·실행 상태|[검증 기록](docs/validation.md)|
|가상 데이터 검사|[DB 계약 검사](tests/test_clarity.py), [비교 경계 검사](tests/test_comparison.py)|

## 실행 상태

기본 EDA는 실제 Colab에서 원본 5개 해시 일치, 분석 검사 38개·해석 구분 검사 39개를 확인했습니다. 추가 비교는 로컬에서 실행하고 경계 조건 검사 8개를 통과했습니다. DB 직렬화 계약 검사 6개도 제공하며, Colab에서는 실제 MariaDB 서버에 연결하지 않았습니다. **추가 비교의 Colab 실행은 아직 확인하지 않았습니다.** 이 기록은 임상 의미·모델 성능 검증이 아닙니다.

## Colab에서 실행

1. 비교까지 실행하려면 `01_sensor_eda_and_comparison.ipynb`를 내려받아 Colab의 노트 업로드로 엽니다.
2. CPU 런타임을 연결하고 아래 원본 5개를 세션의 `/content`에 올립니다. **업로드가 모두 끝난 뒤** 실행합니다.
3. 위에서부터 모두 실행합니다. 필요한 코드가 노트북에 포함되어 있습니다.
4. 비교표·그래프·해설을 확인합니다. 결과는 `/content/results_comparison/`에 생성됩니다.
5. 마지막 셀의 `DOWNLOAD_PRIVATE_RESULTS=True`로 결과 ZIP을 개인 환경에 내려받을 수 있습니다. 이 ZIP은 공유 대상이 아닙니다.

```text
raw_gateway_log_20260601_20260613.csv
raw_motion_20260613.csv
raw_equipment_log_2026q2.csv
raw_patient_device_list_20260613.xlsx
raw_legacy_risk_assessment.xlsx
```

## 로컬에서 실행

Python 3.12 환경에서 실행했습니다. 아래 명령은 이 폴더에서 실행합니다. 제공 샘플 구조·행 수를 검사하는 코드이므로 다른 데이터 버전은 먼저 계약을 검토하세요.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_analysis.py --data-dir data/raw --output-dir results_private
```

기본 EDA만 실행하려면 `--eda-only`를 추가합니다. 기존 결과로 비교만 실행할 때는 다음을 사용합니다.

```bash
python compare_methods.py --data-dir results_private/cleaned --output-dir results_private/comparison
```

## 생성되는 상세 결과와 공유 범위

`results_private/cleaned/`는 원문 보존 표, `audit/`는 원본 행 추적, `summary/`·`figures/`·`docs/`는 기본 분석, `comparison/`은 추가 실험입니다. `comparison/private/`에는 보간값과 행별 제외 사유가 있습니다.

저장소에는 실행 코드·출력 제거 노트북·문서·집계표·식별자 미표시 그래프를 올렸습니다. 원본 CSV/Excel, 환자·장비별 상세 표, 행별 감사 기록, 보간 추정값 상세, 개인 실행 ZIP·DB 접속 정보는 포함하지 않았습니다. 테스트 식별자는 코드로 만든 가상 예시입니다.

## 다음 단계

공식 항목·단위·오류 코드, 시각 역할·시간대, 상태 코드, 장비 배정 이력과 위험 판정의 근거·시점을 기업에 확인할 예정입니다. 실시간으로 사용 가능한 과거 정보만으로 처리하고 위험 신호가 보존되는지 검토한 뒤 모델 학습으로 진행합니다. 현재 모델 학습·임상 위험 판정·알림 성능을 완료한 단계는 아닙니다.
